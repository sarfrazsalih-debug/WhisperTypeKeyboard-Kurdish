package me.trion.whispertype.voice

import com.k2fsa.sherpa.onnx.OfflineModelConfig
import com.k2fsa.sherpa.onnx.OfflineQwen3AsrModelConfig
import com.k2fsa.sherpa.onnx.OfflineRecognizer
import com.k2fsa.sherpa.onnx.OfflineRecognizerConfig
import java.io.File

/**
 * Offline sherpa-onnx wrapper for fine-tuned Kurdish Qwen3-ASR-0.6B models.
 *
 * Uses greedy decoding (temperature = 1e-6f) and passes the tokenizer directory
 * derived from [tokenizerVocabPath] (`tokenizer/vocab.json`).
 */
class SherpaQwen3AsrEngine(
    convFrontendPath: String,
    encoderPath: String,
    decoderPath: String,
    tokenizerVocabPath: String,
    numThreads: Int = 4,
    maxTotalLen: Int = 512,
    maxNewTokens: Int = 128,
) : AsrEngine {
    private val tokenizerDir = File(tokenizerVocabPath).parentFile?.absolutePath ?: tokenizerVocabPath

    private val recognizer = OfflineRecognizer(
        assetManager = null,
        config = OfflineRecognizerConfig(
            modelConfig = OfflineModelConfig(
                qwen3Asr = OfflineQwen3AsrModelConfig(
                    convFrontend = convFrontendPath,
                    encoder = encoderPath,
                    decoder = decoderPath,
                    tokenizer = tokenizerDir,
                    maxTotalLen = maxTotalLen,
                    maxNewTokens = maxNewTokens,
                    temperature = 1e-6f,
                    topP = 1.0f,
                ),
                numThreads = numThreads,
                provider = "cpu",
            ),
            decodingMethod = "greedy_search",
        ),
    )

    override fun transcribe(samples: FloatArray, sampleRate: Int): String {
        val stream = recognizer.createStream()
        try {
            val padded = padToMinimum(samples, sampleRate)
            stream.acceptWaveform(padded, sampleRate)
            recognizer.decode(stream)
            return formatTranscript(cleanQwen3Output(recognizer.getResult(stream).text))
        } finally {
            stream.release()
        }
    }

    override fun release() {
        recognizer.release()
    }

    companion object {
        private const val MIN_SECONDS = 0.5f

        /** Pad ultra-short clips to 0.5s so the conv frontend never underflows. */
        internal fun padToMinimum(samples: FloatArray, sampleRate: Int): FloatArray {
            val minSamples = (sampleRate * MIN_SECONDS).toInt()
            if (samples.size >= minSamples) return samples
            val padded = FloatArray(minSamples)
            samples.copyInto(padded, 0)
            return padded
        }

        /** Strip any Qwen3 `language ...<asr_text>` prefix if present. */
        internal fun cleanQwen3Output(raw: String): String {
            val idx = raw.indexOf("<asr_text>")
            val body = if (idx >= 0) raw.substring(idx + "<asr_text>".length) else raw
            return body
                .replace("<|im_end|>", "")
                .replace("<|endoftext|>", "")
                .trim()
        }
    }
}
