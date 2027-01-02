package app.absentmotion.ai

import org.json.JSONObject
import java.io.Closeable
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel

internal const val NARA_VOCAB = 9865
internal const val NARA_BLANK = 0
internal const val NARA_BEAM = 16
internal const val NARA_TOPK = 10
internal const val NARA_ALPHA = 0.6f
internal const val NARA_RATE = 16000
private const val NARA_CHUNK = 160_000
private const val NARA_LOOKUP_LIMIT = 200_000

internal class NaraStep(val score: Float, val state: IntArray)

internal class NaraFrame(val ids: IntArray, val scores: FloatArray)

internal class NaraLanguageModel(path: File) : Closeable {
    private val file = RandomAccessFile(path, "r")
    private val data: ByteBuffer
    private val start: Int
    private val keyWidth: Int
    private val offsets: IntArray
    private val counts: IntArray
    private val vocab: Map<String, Int>
    private val unknown: Int
    private val lookups = HashMap<Long, FloatArray>()
    private val steps = HashMap<Long, NaraStep>()
    val bos: IntArray

    init {
        data = file.channel.map(FileChannel.MapMode.READ_ONLY, 0, file.length()).order(ByteOrder.LITTLE_ENDIAN)
        val magic = ByteArray(8)
        data.position(0)
        data.get(magic)
        check(String(magic, Charsets.US_ASCII) == "NARALM01") { "not a Nara language model" }
        val length = data.getInt(8)
        val header = ByteArray(length)
        data.position(12)
        data.get(header)
        val json = JSONObject(String(header, Charsets.UTF_8))
        keyWidth = json.getInt("keyWidth")
        val words = json.getJSONArray("vocab")
        val map = HashMap<String, Int>(words.length() * 2)
        for (i in 0 until words.length()) map[words.getString(i)] = i
        vocab = map
        unknown = map["<unk>"] ?: 0
        bos = intArrayOf(map["<s>"] ?: 1)
        val blocks = json.getJSONArray("blocks")
        offsets = IntArray(blocks.length()) { blocks.getJSONObject(it).getInt("offset") }
        counts = IntArray(blocks.length()) { blocks.getJSONObject(it).getInt("count") }
        start = 12 + length
    }

    override fun close() {
        lookups.clear()
        steps.clear()
        runCatching { file.channel.close() }
        file.close()
    }

    private fun lookup(ids: IntArray): FloatArray? {
        if (ids.isEmpty()) return null
        var key = ids.size.toLong()
        for (id in ids) key = (key shl 8) or (id.toLong() and 0xFF)
        lookups[key]?.let { return if (it.isEmpty()) null else it }
        val order = ids.size
        val first = start + offsets[order - 1]
        val keyLength = order * keyWidth
        val record = keyLength + 8
        var low = 0
        var high = counts[order - 1]
        var found: FloatArray? = null
        while (low < high) {
            val middle = (low + high) ushr 1
            val at = first + middle * record
            var cmp = 0
            var k = 0
            while (k < keyLength && cmp == 0) {
                cmp = (data.get(at + k).toInt() and 0xFF) - ids[k / keyWidth]
                k++
            }
            if (cmp < 0) low = middle + 1
            else if (cmp > 0) high = middle
            else {
                found = floatArrayOf(data.getFloat(at + keyLength), data.getFloat(at + keyLength + 4))
                break
            }
        }
        if (lookups.size > NARA_LOOKUP_LIMIT) lookups.clear()
        lookups[key] = found ?: FloatArray(0)
        return found
    }

    fun advance(state: IntArray, char: Char): NaraStep {
        var key = state.size.toLong()
        for (id in state) key = (key shl 8) or (id.toLong() and 0xFF)
        key = (key shl 16) or char.code.toLong()
        steps[key]?.let { return it }
        val word = if (char == ' ') "▁" else char.toString()
        val index = vocab[word] ?: unknown
        var history = state
        var backoff = 0f
        var result = NaraStep(backoff, state)
        while (true) {
            val found = lookup(history + index)
            if (found != null) {
                val combined = state + index
                val grown = IntArray(minOf(5, combined.size))
                val from = combined.size - grown.size
                for (i in grown.indices) grown[i] = combined[from + i]
                result = NaraStep(backoff + found[0], grown)
                break
            }
            if (history.isEmpty()) break
            val context = lookup(history)
            if (context != null) backoff += context[1]
            history = history.copyOfRange(1, history.size)
        }
        if (steps.size > NARA_LOOKUP_LIMIT) steps.clear()
        steps[key] = result
        return result
    }
}

internal class NaraSyllables {
    class State(val buffer: String, val initial: Boolean)

    private val onset = Regex("[$ONSET]")
    private val policed = Regex("[$ONSET$MARKS_RANGE]")
    private val burmese = Regex("[$ONSET$MARKS_RANGE$DIGITS]")
    private val double = Regex("([$MARKS])\\1")
    private val pileup = Regex("[ုူ]{2,}|[ိီ]{2,}|[ာါ]{2,}|[ေဲ]{2,}")
    private val asatOk = Regex("(?:[$CONS$EXTRA_CONS$INDEP][$MEDIALS]*|[ာါ])[$TONES]?$ASAT")
    private val medialOrder = Regex("^ျ?ြ?ွ?ှ?$")
    private val noNucleus = Regex("^[$ONSET][$MEDIALS]*$ASAT[$TONES]?$")
    private val afterAsat = Regex("$ASAT[$ONSET]")

    fun start(): Set<State> = setOf(State("", true))

    fun step(states: Set<State>, ch: Char): Set<State>? {
        if (!policed.matches(ch.toString())) {
            if (states.none { it.buffer.isEmpty() || done(it.buffer, it.initial) }) return null
            return setOf(State("", ch in WORD_RESET))
        }
        val next = LinkedHashSet<State>()
        for (state in states) {
            val grown = state.buffer + ch
            if (feasible(grown)) next += State(grown, state.initial)
            val initial = if (state.buffer.isEmpty()) state.initial else false
            if ((state.buffer.isEmpty() || done(state.buffer, state.initial)) && feasible(ch.toString())) next += State(ch.toString(), initial)
        }
        return if (next.isEmpty()) null else next
    }

    fun canFinish(states: Set<State>): Boolean = states.any { it.buffer.isEmpty() || done(it.buffer, it.initial) }

    fun isBurmese(ch: Char): Boolean = burmese.matches(ch.toString())

    private fun marksOk(s: String): Boolean {
        if (double.containsMatchIn(s) || pileup.containsMatchIn(s) || afterAsat.containsMatchIn(s)) return false
        if (s.count { it == ASAT } > 2) return false
        return medialOrder.matches(s.filter { it in MEDIALS })
    }

    private fun asatOk(s: String): Boolean {
        for (i in s.indices) {
            if (s[i] != ASAT) continue
            if (!asatOk.containsMatchIn(s.substring(0, i + 1))) return false
        }
        return true
    }

    private fun syllableOk(s: String, wordInitial: Boolean): Boolean {
        if (s.isEmpty() || s.length > MAX_SYL) return false
        if (!onset.containsMatchIn(s[0].toString())) return false
        if (s.endsWith(VIRAMA)) return false
        if (!marksOk(s) || !asatOk(s)) return false
        if (wordInitial && noNucleus.matches(s)) return false
        return true
    }

    private fun feasible(s: String): Boolean {
        if (s.length > MAX_SYL || !marksOk(s) || !asatOk(s)) return false
        return onset.containsMatchIn(s[0].toString())
    }

    private fun done(s: String, wordInitial: Boolean): Boolean = syllableOk(s, wordInitial)

    private companion object {
        const val CONS = "က-အ"
        const val INDEP = "ဣ-ဪ"
        const val SYMBOL = "၌၍၎၏"
        const val VIRAMA = '္'
        const val ASAT = '်'
        const val MEDIALS = "ျြွှ"
        const val TONES = "့း"
        const val MARKS = "ါာိီုူေဲံ့းျြွှ်္"
        const val MARKS_RANGE = "ါ-ှ"
        const val DIGITS = "၀၁၂၃၄၅၆၇၈၉"
        const val EXTRA_CONS = "ဿၐ-ၙ"
        const val ONSET = "$CONS$INDEP$SYMBOL$EXTRA_CONS"
        const val MAX_SYL = 10
        val WORD_RESET = " \t\n\r\u00a0\u200b။၊".toSet()
    }
}

internal class NaraDecoder(sarJson: File) : Closeable {
    private val id2char: Map<Int, String>
    private val gate = NaraSyllables()
    private val lm: NaraLanguageModel

    init {
        val json = JSONObject(sarJson.readText())
        check(json.getInt("vocabSize") == NARA_VOCAB) { "unexpected Nara vocabulary" }
        check(json.getInt("blankId") == NARA_BLANK) { "unexpected Nara blank token" }
        val map = json.getJSONObject("id2char")
        val chars = HashMap<Int, String>(map.length() * 2)
        for (key in map.keys()) chars[key.toInt()] = map.getString(key)
        id2char = chars
        lm = NaraLanguageModel(File(sarJson.parentFile, "language.lm"))
    }

    override fun close() {
        lm.close()
    }

    fun charOf(id: Int): String? = id2char[id]

    fun decode(frames: List<NaraFrame>, cancelled: () -> Boolean = { false }): String {
        val beams = LinkedHashMap<String, Beam>()
        beams[""] = Beam(0f, Float.NEGATIVE_INFINITY, 0f, lm.bos, gate.start())
        for (frame in frames) {
            if (cancelled()) break
            val shift = frame.scores[0]
            val following = LinkedHashMap<String, Beam>()
            for ((prefix, beam) in beams) {
                val total = logSum(beam.pb, beam.pnb)
                val last = if (prefix.isEmpty()) null else prefix[prefix.length - 1]
                for (c in frame.ids.indices) {
                    val index = frame.ids[c]
                    val lp = frame.scores[c] - shift
                    if (index == NARA_BLANK) {
                        val item = following.getOrPut(prefix) { Beam(Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY, 0f, beam.state, beam.syllables) }
                        item.pb = logSum(item.pb, total + lp)
                        item.lm = beam.lm
                        item.state = beam.state
                        item.syllables = beam.syllables
                        continue
                    }
                    val char = id2char[index]?.firstOrNull() ?: continue
                    val nextSyllables = gate.step(beam.syllables, char) ?: continue
                    val next = lm.advance(beam.state, char)
                    val nextPrefix = prefix + char
                    var probability = total + lp
                    if (last != null && char == last) {
                        val item = following.getOrPut(prefix) { Beam(Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY, 0f, beam.state, beam.syllables) }
                        item.pnb = logSum(item.pnb, beam.pnb + lp)
                        item.lm = beam.lm
                        item.state = beam.state
                        item.syllables = beam.syllables
                        probability = beam.pb + lp
                    }
                    val grown = following.getOrPut(nextPrefix) { Beam(Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY, 0f, next.state, nextSyllables) }
                    grown.pnb = logSum(grown.pnb, probability)
                    grown.lm = beam.lm + next.score
                    grown.state = next.state
                    grown.syllables = nextSyllables
                }
            }
            if (following.isEmpty()) break
            beams.clear()
            following.entries.sortedByDescending { logSum(it.value.pb, it.value.pnb) + NARA_ALPHA * it.value.lm }
                .take(NARA_BEAM).forEach { beams[it.key] = it.value }
        }
        val legal = beams.filterValues { gate.canFinish(it.syllables) }
        val pool = if (legal.isEmpty()) beams else legal
        return pool.maxByOrNull { logSum(it.value.pb, it.value.pnb) + NARA_ALPHA * it.value.lm }?.key.orEmpty()
    }

    private class Beam(var pb: Float, var pnb: Float, var lm: Float, var state: IntArray, var syllables: Set<NaraSyllables.State>)

    private fun logSum(a: Float, b: Float): Float {
        if (a == Float.NEGATIVE_INFINITY) return b
        if (b == Float.NEGATIVE_INFINITY) return a
        val high = maxOf(a, b)
        return high + kotlin.math.ln(kotlin.math.exp(a - high) + kotlin.math.exp(b - high))
    }
}

internal object NaraSar {
    const val BASE = "https://huggingface.co/YeeNyunn/nara-sar/resolve/main"
    const val NAME = "acoustic.onnx"
    const val BYTES = 365_906_429L
    const val SHA256 = "f16c6e4bc3274699004bef99af18bb4be08add6ec7d8b0a036fa48210cdab058"
    const val LM_NAME = "language.lm"
    const val LM_BYTES = 83_704_940L
    const val LM_SHA256 = "a3d35159009285b32973acbfea40ebc1dd03df71032b83119217f255d4ce3558"
    const val CONFIG_NAME = "sar.json"
    const val CONFIG_BYTES = 185_781L
    const val CONFIG_SHA256 = "2ccd3f72f3db378ec2a2749d99ed8e28e532a356d8ed0ab634c2962f75852571"
    const val TOTAL = BYTES + LM_BYTES + CONFIG_BYTES
    const val FOLDER = "models/nara"

    fun transcribe(dir: File, pcm: FloatArray, logits: (FloatArray) -> FloatArray?, progress: (Int) -> Unit, cancelled: () -> Boolean): List<RawWord> {
        if (pcm.isEmpty()) return emptyList()
        val decoder = NaraDecoder(File(dir, CONFIG_NAME))
        try {
            val words = ArrayList<RawWord>()
            val edges = chunkEdges(pcm)
            edges.forEachIndexed { n, edge ->
                if (cancelled()) return emptyList()
                val chunk = normalize(pcm, edge[0], edge[1])
                val out = logits(chunk) ?: error("nara inference failed")
                val frames = out.size / NARA_VOCAB
                if (frames <= 0) return@forEachIndexed
                val frameMs = chunk.size * 1000.0 / NARA_RATE / frames
                val startMs = edge[0] * 1000.0 / NARA_RATE
                val text = decoder.decode(topK(out, frames), cancelled)
                if (text.isNotBlank()) words += wordTimes(text, greedy(out, frames, decoder), frameMs, startMs, edge[0] * 1000.0 / NARA_RATE + chunk.size * 1000.0 / NARA_RATE)
                progress((n + 1) * 100 / edges.size)
            }
            return words
        } finally {
            decoder.close()
        }
    }

    private fun chunkEdges(samples: FloatArray): List<IntArray> {
        val edges = ArrayList<IntArray>()
        var start = 0
        while (start < samples.size) {
            var end = minOf(start + NARA_CHUNK, samples.size)
            if (end < samples.size) {
                var quietest = Double.MAX_VALUE
                var at = end - 32_000
                while (at <= end - 3_200) {
                    var energy = 0.0
                    for (i in at until at + 3_200) energy += samples[i].toDouble() * samples[i]
                    if (energy < quietest) {
                        quietest = energy
                        end = maxOf(start + 128_000, at + 1_600)
                    }
                    at += 320
                }
            }
            if (samples.size - end < 4_000) end = samples.size
            edges += intArrayOf(start, end)
            start = end
        }
        return edges
    }

    private fun normalize(samples: FloatArray, from: Int, to: Int): FloatArray {
        val n = to - from
        var sum = 0.0
        for (i in 0 until n) sum += samples[from + i]
        val mean = sum / n
        val out = FloatArray(n)
        var squares = 0.0
        for (i in 0 until n) {
            val v = samples[from + i] - mean
            out[i] = v.toFloat()
            squares += v * v
        }
        val scale = 1.0 / kotlin.math.sqrt(squares / n + 1e-5)
        for (i in 0 until n) out[i] = (out[i] * scale).toFloat()
        return out
    }

    internal fun topK(logits: FloatArray, frames: Int): List<NaraFrame> {
        val out = ArrayList<NaraFrame>(frames)
        val ids = IntArray(NARA_TOPK)
        val scores = FloatArray(NARA_TOPK)
        for (f in 0 until frames) {
            val base = f * NARA_VOCAB
            java.util.Arrays.fill(scores, Float.NEGATIVE_INFINITY)
            for (v in 0 until NARA_VOCAB) {
                val score = logits[base + v]
                if (score <= scores[NARA_TOPK - 1]) continue
                var at = NARA_TOPK - 1
                while (at > 0 && scores[at - 1] < score) {
                    scores[at] = scores[at - 1]
                    ids[at] = ids[at - 1]
                    at--
                }
                scores[at] = score
                ids[at] = v
            }
            out += NaraFrame(ids.copyOf(), scores.copyOf())
        }
        return out
    }

    private fun greedy(logits: FloatArray, frames: Int, decoder: NaraDecoder): List<Pair<Char, Int>> {
        val out = ArrayList<Pair<Char, Int>>()
        var previous = -1
        for (f in 0 until frames) {
            val base = f * NARA_VOCAB
            var best = 0
            var score = logits[base]
            for (v in 1 until NARA_VOCAB) {
                val value = logits[base + v]
                if (value > score) {
                    score = value
                    best = v
                }
            }
            if (best == NARA_BLANK) {
                previous = -1
                continue
            }
            if (best != previous) {
                decoder.charOf(best)?.firstOrNull()?.let { out += it to f }
            }
            previous = best
        }
        return out
    }

    private fun wordTimes(text: String, marks: List<Pair<Char, Int>>, frameMs: Double, startMs: Double, endMs: Double): List<RawWord> {
        val times = DoubleArray(text.length) { Double.NaN }
        var at = 0
        for (i in text.indices) {
            var j = at
            while (j < marks.size && marks[j].first != text[i]) j++
            if (j < marks.size) {
                times[i] = startMs + marks[j].second * frameMs
                at = j + 1
            }
        }
        var previous = startMs
        var i = 0
        while (i < text.length) {
            if (!times[i].isNaN()) {
                previous = times[i]
                i++
                continue
            }
            var end = i
            while (end < text.length && times[end].isNaN()) end++
            val until = if (end < text.length) times[end] else previous
            val steps = end - i + 1
            for (k in i until end) times[k] = previous + (until - previous) * (k - i + 1) / steps
            i = end
        }
        val words = ArrayList<RawWord>()
        var w = 0
        while (w < text.length) {
            if (text[w].isWhitespace()) {
                w++
                continue
            }
            var j = w
            while (j < text.length && !text[j].isWhitespace()) j++
            val from = times[w].coerceIn(startMs, endMs)
            val to = (times[j - 1] + frameMs).coerceIn(from + frameMs, endMs)
            words += RawWord(text.substring(w, j), from.toInt(), to.toInt(), -1)
            w = j
        }
        return words
    }
}
