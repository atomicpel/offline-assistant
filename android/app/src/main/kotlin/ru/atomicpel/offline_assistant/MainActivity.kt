package ru.atomicpel.offline_assistant

import android.Manifest
import android.app.ActivityManager
import android.app.SearchManager
import android.app.role.RoleManager
import android.content.ActivityNotFoundException
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.media.AudioAttributes
import android.media.AudioFocusRequest
import android.media.AudioManager
import android.media.ToneGenerator
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.provider.OpenableColumns
import android.provider.Settings
import android.view.WindowManager
import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.EventChannel
import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel
import java.util.concurrent.Executors

class MainActivity : FlutterActivity() {
    companion object {
        private const val REQ_MIC = 1001
        private const val REQ_PICK_MODEL = 1002

        /** Intents sent by the system when the assistant button / headset button is used. */
        private val VOICE_ACTIONS = setOf(
            Intent.ACTION_ASSIST,
            Intent.ACTION_VOICE_COMMAND,
            "android.intent.action.VOICE_ASSIST",
            "android.speech.action.VOICE_SEARCH_HANDS_FREE",
            "android.speech.action.WEB_SEARCH",
        )
    }

    private val main = Handler(Looper.getMainLooper())
    private val io = Executors.newCachedThreadPool()            // assets, files
    private val audioIo = Executors.newSingleThreadExecutor()  // microphone start/stop

    private var events: EventChannel.EventSink? = null
    private var audioSink: EventChannel.EventSink? = null
    private var pendingTrigger: Map<String, Any?>? = null

    private var micResult: MethodChannel.Result? = null
    private var pickResult: MethodChannel.Result? = null

    private lateinit var capture: AudioCapture
    private val player = PcmPlayer()
    private lateinit var systemTts: SystemTts
    private var focusRequest: AudioFocusRequest? = null
    private var tone: ToneGenerator? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        handleIntent(intent, coldStart = true)
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        handleIntent(intent, coldStart = false)
    }

    private fun handleIntent(intent: Intent?, coldStart: Boolean) {
        val action = intent?.action ?: return
        if (action in VOICE_ACTIONS) {
            showOverLockScreen(true)
            val trigger = mapOf<String, Any?>(
                "type" to "trigger",
                "action" to action,
                "query" to intent.getStringExtra(SearchManager.QUERY),
            )
            val sink = events
            if (!coldStart && sink != null) sink.success(trigger) else pendingTrigger = trigger
        } else if (action == Intent.ACTION_MAIN) {
            showOverLockScreen(false)
            smokeTrigger(intent)?.let { pendingTrigger = it }
        }
    }

    /**
     * Self-test used by the CI emulator run: `am start ... --es smoke_model file://<file>`.
     * Only files inside the app's own external folder are accepted.
     */
    private fun smokeTrigger(intent: Intent): Map<String, Any?>? {
        val model = intent.getStringExtra("smoke_model") ?: return null
        val own = getExternalFilesDir(null)?.canonicalPath ?: return null
        val uri = Uri.parse(model)
        val path = uri.path ?: return null
        if (uri.scheme != "file" || !java.io.File(path).canonicalPath.startsWith("$own/")) return null
        return mapOf(
            "type" to "smoke",
            "model" to model,
            "question" to intent.getStringExtra("smoke_question"),
        )
    }

    private fun showOverLockScreen(enable: Boolean) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O_MR1) {
            setShowWhenLocked(enable)
            setTurnScreenOn(enable)
        } else {
            @Suppress("DEPRECATION")
            val flags = WindowManager.LayoutParams.FLAG_SHOW_WHEN_LOCKED or
                WindowManager.LayoutParams.FLAG_TURN_SCREEN_ON
            if (enable) window.addFlags(flags) else window.clearFlags(flags)
        }
    }

    override fun configureFlutterEngine(flutterEngine: FlutterEngine) {
        super.configureFlutterEngine(flutterEngine)
        val messenger = flutterEngine.dartExecutor.binaryMessenger

        capture = AudioCapture(
            this,
            onData = { bytes -> main.post { audioSink?.success(bytes) } },
            onError = { message -> emit(mapOf("type" to "captureError", "message" to message)) },
        )
        systemTts = SystemTts(this) { id, ok -> emit(mapOf("type" to "ttsDone", "id" to id, "ok" to ok)) }

        EventChannel(messenger, "assistant/events").setStreamHandler(object : EventChannel.StreamHandler {
            override fun onListen(arguments: Any?, sink: EventChannel.EventSink?) {
                events = sink
            }

            override fun onCancel(arguments: Any?) {
                events = null
            }
        })
        EventChannel(messenger, "assistant/audio").setStreamHandler(object : EventChannel.StreamHandler {
            override fun onListen(arguments: Any?, sink: EventChannel.EventSink?) {
                audioSink = sink
            }

            override fun onCancel(arguments: Any?) {
                audioSink = null
            }
        })
        MethodChannel(messenger, "assistant/native").setMethodCallHandler { call, result ->
            try {
                onMethodCall(call, result)
            } catch (e: Exception) {
                result.error("native", e.message ?: e.toString(), null)
            }
        }
    }

    private fun emit(event: Map<String, Any?>) {
        main.post { events?.success(event) }
    }

    private fun onMethodCall(call: MethodCall, result: MethodChannel.Result) {
        when (call.method) {
            "getInfo" -> result.success(info())
            "takeTrigger" -> {
                result.success(pendingTrigger)
                pendingTrigger = null
            }
            "prepareAssets" -> io.execute {
                try {
                    val dir = ModelAssets(this).prepare { done, total ->
                        emit(mapOf("type" to "assets", "done" to done, "total" to total))
                    }
                    main.post { result.success(dir.absolutePath) }
                } catch (e: Exception) {
                    main.post { result.error("assets", e.message ?: e.toString(), null) }
                }
            }
            "hasMicPermission" -> result.success(hasMic())
            "requestMicPermission" -> {
                if (hasMic()) {
                    result.success(true)
                } else {
                    micResult?.success(false)
                    micResult = result
                    requestPermissions(arrayOf(Manifest.permission.RECORD_AUDIO), REQ_MIC)
                }
            }
            "pickModel" -> {
                pickResult?.success(null)
                pickResult = result
                val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
                    addCategory(Intent.CATEGORY_OPENABLE)
                    type = "*/*"
                }
                try {
                    @Suppress("DEPRECATION")
                    startActivityForResult(intent, REQ_PICK_MODEL)
                } catch (e: ActivityNotFoundException) {
                    pickResult = null
                    result.error("picker", "Нет приложения для выбора файлов", null)
                }
            }
            "modelFileInfo" -> {
                val uri = call.argument<String>("uri")!!
                io.execute {
                    val info = try {
                        fileInfo(Uri.parse(uri))
                    } catch (e: Exception) {
                        null
                    }
                    main.post { result.success(info) }
                }
            }
            "copyModel" -> {
                val uri = Uri.parse(call.argument<String>("uri")!!)
                val name = call.argument<String>("name") ?: "model.gguf"
                val folder = call.argument<String>("folder") ?: "llm"
                io.execute {
                    try {
                        val path = copyModel(uri, name, folder)
                        main.post { result.success(path) }
                    } catch (e: Exception) {
                        main.post { result.error("copy", e.message ?: e.toString(), null) }
                    }
                }
            }
            "cancelCopy" -> {
                copyCancelled = true
                result.success(null)
            }
            "deleteFile" -> {
                val f = java.io.File(call.argument<String>("path")!!)
                // only files inside the app's own folder
                val ok = f.canonicalPath.startsWith(filesDir.canonicalPath + "/") && f.delete()
                result.success(ok)
            }
            "openModelFd" -> {
                val uri = call.argument<String>("uri")!!
                io.execute {
                    try {
                        val pfd = contentResolver.openFileDescriptor(Uri.parse(uri), "r")
                            ?: throw IllegalStateException("Файл недоступен")
                        val fd = pfd.detachFd()
                        main.post { result.success(fd) }
                    } catch (e: Exception) {
                        main.post {
                            result.error("open", "Нет доступа к файлу модели, выберите его заново (${e.message})", null)
                        }
                    }
                }
            }
            "startCapture" -> {
                val preferBluetooth = call.argument<Boolean>("preferBluetooth") ?: true
                audioIo.execute {
                    try {
                        val bluetooth = capture.start(preferBluetooth)
                        main.post { result.success(mapOf("bluetooth" to bluetooth, "sampleRate" to AudioCapture.SAMPLE_RATE)) }
                    } catch (e: Exception) {
                        main.post { result.error("capture", "Не удалось включить микрофон: ${e.message}", null) }
                    }
                }
            }
            "stopCapture" -> audioIo.execute {
                capture.stop()
                main.post { result.success(null) }
            }
            "bluetoothHeadset" -> result.success(capture.bluetoothHeadsetAvailable())
            "playerBegin" -> {
                player.begin(call.argument<Int>("sampleRate") ?: 22050)
                result.success(null)
            }
            "playerWrite" -> {
                player.write(call.argument<ByteArray>("pcm")!!)
                result.success(null)
            }
            "playerFinish" -> player.finish { main.post { result.success(null) } }
            "playerStop" -> {
                player.stop()
                result.success(null)
            }
            "ttsInit" -> systemTts.init { ok, message ->
                result.success(mapOf("ok" to ok, "message" to message))
            }
            "ttsSpeak" -> {
                val ok = systemTts.speak(
                    call.argument<String>("text") ?: "",
                    call.argument<String>("id") ?: "",
                    (call.argument<Double>("rate") ?: 1.0).toFloat(),
                )
                result.success(ok)
            }
            "ttsStop" -> {
                systemTts.stop()
                result.success(null)
            }
            "beep" -> {
                beep(call.argument<String>("kind") ?: "start")
                result.success(null)
            }
            "setSessionActive" -> {
                setSessionActive(call.argument<Boolean>("active") ?: false)
                result.success(null)
            }
            "openAssistantSettings" -> result.success(openAssistantSettings())
            "openAppSettings" -> {
                startActivity(
                    Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS, Uri.fromParts("package", packageName, null))
                )
                result.success(true)
            }
            "isDefaultAssistant" -> result.success(isDefaultAssistant())
            "moveToBack" -> result.success(moveTaskToBack(true))
            else -> result.notImplemented()
        }
    }

    private fun info(): Map<String, Any?> {
        val am = getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        val mem = ActivityManager.MemoryInfo()
        am.getMemoryInfo(mem)
        return mapOf(
            "nativeLibDir" to applicationInfo.nativeLibraryDir,
            "filesDir" to filesDir.absolutePath,
            "sdk" to Build.VERSION.SDK_INT,
            "device" to "${Build.MANUFACTURER} ${Build.MODEL}",
            "totalRamMb" to (mem.totalMem / (1024 * 1024)),
            "availRamMb" to (mem.availMem / (1024 * 1024)),
            "cpus" to Runtime.getRuntime().availableProcessors(),
            "freeStorageMb" to (android.os.StatFs(filesDir.path).availableBytes / (1024 * 1024)),
            "versionName" to packageVersion().first,
            "versionCode" to packageVersion().second,
        )
    }

    private fun packageVersion(): Pair<String, Long> = try {
        val pi = packageManager.getPackageInfo(packageName, 0)
        val code = if (Build.VERSION.SDK_INT >= 28) pi.longVersionCode else @Suppress("DEPRECATION") pi.versionCode.toLong()
        Pair(pi.versionName ?: "", code)
    } catch (_: Exception) {
        Pair("", 0L)
    }

    private fun hasMic(): Boolean =
        checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == REQ_MIC) {
            micResult?.success(hasMic())
            micResult = null
        }
    }

    @Deprecated("Deprecated in Java")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        @Suppress("DEPRECATION")
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode != REQ_PICK_MODEL) return
        val result = pickResult ?: return
        pickResult = null
        val uri = data?.data
        if (resultCode != RESULT_OK || uri == null) {
            result.success(null)
            return
        }
        try {
            contentResolver.takePersistableUriPermission(uri, Intent.FLAG_GRANT_READ_URI_PERMISSION)
        } catch (_: SecurityException) {
            // not persistable: works until reboot
        }
        io.execute {
            val info = try {
                fileInfo(uri)
            } catch (e: Exception) {
                mapOf("uri" to uri.toString(), "name" to (uri.lastPathSegment ?: "model.gguf"), "size" to -1L)
            }
            main.post { result.success(info) }
        }
    }

    @Volatile
    private var copyCancelled = false

    /**
     * Copies the model into the app's private storage: reading it from there is
     * many times faster than through the shared-storage (Download) layer.
     */
    private fun copyModel(uri: Uri, name: String, folder: String): String {
        copyCancelled = false
        val dir = java.io.File(filesDir, if (folder == "draft") "draft" else "llm").apply { mkdirs() }
        val safeName = name.replace(Regex("[^A-Za-z0-9._-]"), "_").ifEmpty { "model.gguf" }
        val target = java.io.File(dir, safeName)
        val part = java.io.File(dir, "$safeName.part")

        val size = (fileInfo(uri)["size"] as? Long) ?: -1L
        val free = android.os.StatFs(dir.path).availableBytes
        if (size > 0 && free < size + 512L * 1024 * 1024) {
            throw IllegalStateException(
                "Мало места: нужно %.1f ГБ, свободно %.1f ГБ".format(size / 1e9, free / 1e9)
            )
        }
        // Remove older copies: only one model is kept.
        dir.listFiles()?.forEach { if (it.name != safeName) it.delete() }
        if (target.exists() && size > 0 && target.length() == size) return target.absolutePath

        val pfd = contentResolver.openFileDescriptor(uri, "r") ?: throw IllegalStateException("Файл недоступен")
        pfd.use {
            java.io.FileInputStream(it.fileDescriptor).use { input ->
                java.io.FileOutputStream(part).use { output ->
                    val buffer = ByteArray(4 shl 20)
                    var done = 0L
                    var last = 0L
                    while (true) {
                        if (copyCancelled) {
                            output.close()
                            part.delete()
                            throw IllegalStateException("Копирование отменено")
                        }
                        val n = input.read(buffer)
                        if (n < 0) break
                        output.write(buffer, 0, n)
                        done += n
                        if (done - last >= (64 shl 20)) {
                            last = done
                            emit(mapOf("type" to "copy", "folder" to folder, "done" to done, "total" to size))
                        }
                    }
                    output.fd.sync()
                }
            }
        }
        if (size > 0 && part.length() != size) {
            part.delete()
            throw IllegalStateException("Файл скопировался не полностью")
        }
        if (!part.renameTo(target)) throw IllegalStateException("Не удалось сохранить копию")
        emit(mapOf("type" to "copy", "folder" to folder, "done" to target.length(), "total" to target.length()))
        return target.absolutePath
    }

    private fun fileInfo(uri: Uri): Map<String, Any?> {
        var name = uri.lastPathSegment ?: "model.gguf"
        var size = -1L
        contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME, OpenableColumns.SIZE), null, null, null)
            ?.use { c ->
                if (c.moveToFirst()) {
                    val ni = c.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                    val si = c.getColumnIndex(OpenableColumns.SIZE)
                    if (ni >= 0 && !c.isNull(ni)) name = c.getString(ni)
                    if (si >= 0 && !c.isNull(si)) size = c.getLong(si)
                }
            }
        return mapOf("uri" to uri.toString(), "name" to name, "size" to size)
    }

    private fun beep(kind: String) {
        try {
            val t = tone ?: ToneGenerator(AudioManager.STREAM_MUSIC, 60).also { tone = it }
            when (kind) {
                "start" -> t.startTone(ToneGenerator.TONE_PROP_BEEP, 120)
                "end" -> t.startTone(ToneGenerator.TONE_PROP_ACK, 120)
                else -> t.startTone(ToneGenerator.TONE_PROP_NACK, 200)
            }
        } catch (_: Exception) {
        }
    }

    private fun setSessionActive(active: Boolean) {
        val am = getSystemService(Context.AUDIO_SERVICE) as AudioManager
        if (active) {
            window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
            if (focusRequest == null) {
                val request = AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT)
                    .setAudioAttributes(
                        AudioAttributes.Builder()
                            .setUsage(AudioAttributes.USAGE_MEDIA)
                            .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                            .build()
                    )
                    .setOnAudioFocusChangeListener { }
                    .build()
                am.requestAudioFocus(request)
                focusRequest = request
            }
        } else {
            window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
            focusRequest?.let { am.abandonAudioFocusRequest(it) }
            focusRequest = null
        }
    }

    private fun openAssistantSettings(): Boolean {
        val candidates = listOf(
            Intent(Settings.ACTION_VOICE_INPUT_SETTINGS),
            Intent(Settings.ACTION_MANAGE_DEFAULT_APPS_SETTINGS),
            Intent(Settings.ACTION_SETTINGS),
        )
        for (intent in candidates) {
            try {
                startActivity(intent)
                return true
            } catch (_: Exception) {
            }
        }
        return false
    }

    private fun isDefaultAssistant(): Boolean {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) return false
        val rm = getSystemService(RoleManager::class.java) ?: return false
        return rm.isRoleAvailable(RoleManager.ROLE_ASSISTANT) && rm.isRoleHeld(RoleManager.ROLE_ASSISTANT)
    }

    override fun onDestroy() {
        if (::capture.isInitialized) capture.stop()
        player.release()
        if (::systemTts.isInitialized) systemTts.shutdown()
        tone?.release()
        tone = null
        setSessionActive(false)
        io.shutdown()
        audioIo.shutdown()
        super.onDestroy()
    }
}
