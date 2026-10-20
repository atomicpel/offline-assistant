package ru.atomicpel.offline_assistant

import android.content.Context
import android.media.AudioAttributes
import android.os.Bundle
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import java.util.Locale

/** Android system text-to-speech (e.g. RHVoice), used when chosen in settings. */
class SystemTts(
    private val context: Context,
    private val onDone: (id: String, ok: Boolean) -> Unit,
) {
    private var tts: TextToSpeech? = null
    private var ready = false
    private val waiting = mutableListOf<(Boolean, String) -> Unit>()

    /** Initializes the engine once; [callback] gets (ok, message). Main thread only. */
    fun init(callback: (Boolean, String) -> Unit) {
        if (ready) {
            callback(true, describe())
            return
        }
        waiting.add(callback)
        if (tts != null) return
        tts = TextToSpeech(context) { status ->
            val engine = tts
            var ok = status == TextToSpeech.SUCCESS && engine != null
            var message = ""
            if (ok && engine != null) {
                val result = engine.setLanguage(Locale.forLanguageTag("ru-RU"))
                if (result == TextToSpeech.LANG_MISSING_DATA || result == TextToSpeech.LANG_NOT_SUPPORTED) {
                    ok = false
                    message = "В системном синтезаторе нет русского голоса"
                } else {
                    engine.setAudioAttributes(
                        AudioAttributes.Builder()
                            .setUsage(AudioAttributes.USAGE_MEDIA)
                            .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                            .build()
                    )
                    engine.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
                        override fun onStart(utteranceId: String?) {}
                        override fun onDone(utteranceId: String?) {
                            utteranceId?.let { onDone(it, true) }
                        }

                        @Deprecated("Deprecated in Java")
                        override fun onError(utteranceId: String?) {
                            utteranceId?.let { onDone(it, false) }
                        }

                        override fun onError(utteranceId: String?, errorCode: Int) {
                            utteranceId?.let { onDone(it, false) }
                        }

                        override fun onStop(utteranceId: String?, interrupted: Boolean) {
                            utteranceId?.let { onDone(it, false) }
                        }
                    })
                    message = describe()
                }
            } else if (message.isEmpty()) {
                message = "Системный синтезатор речи недоступен"
            }
            ready = ok
            if (!ok) {
                tts?.shutdown()
                tts = null
            }
            val callbacks = waiting.toList()
            waiting.clear()
            callbacks.forEach { it(ok, message) }
        }
    }

    private fun describe(): String = tts?.defaultEngine ?: ""

    fun speak(text: String, id: String, rate: Float): Boolean {
        val engine = tts ?: return false
        if (!ready) return false
        engine.setSpeechRate(rate)
        val result = engine.speak(text, TextToSpeech.QUEUE_ADD, Bundle(), id)
        return result == TextToSpeech.SUCCESS
    }

    fun stop() {
        tts?.stop()
    }

    fun shutdown() {
        tts?.shutdown()
        tts = null
        ready = false
    }
}
