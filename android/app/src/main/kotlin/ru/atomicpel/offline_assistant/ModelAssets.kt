package ru.atomicpel.offline_assistant

import android.content.Context
import org.json.JSONObject
import java.io.File

/**
 * Speech models are shipped inside the APK (assets/models, listed in
 * assets/models/manifest.json). sherpa-onnx needs real files, so they are
 * copied once to the app's private storage.
 */
class ModelAssets(private val context: Context) {

    /** Copies the models if needed and returns the directory with them. */
    fun prepare(onProgress: (done: Long, total: Long) -> Unit): File {
        val assets = context.assets
        val manifestText = assets.open("models/manifest.json").bufferedReader().use { it.readText() }
        val manifest = JSONObject(manifestText)
        val version = manifest.getString("version")
        val files = manifest.getJSONArray("files")

        val target = File(context.filesDir, "models")
        val marker = File(target, ".version")

        var total = 0L
        var complete = marker.exists() && marker.readText() == version
        for (i in 0 until files.length()) {
            val entry = files.getJSONObject(i)
            val size = entry.getLong("size")
            total += size
            val f = File(target, entry.getString("path"))
            if (!f.exists() || f.length() != size) complete = false
        }
        if (complete) {
            onProgress(total, total)
            return target
        }

        if (target.exists()) target.deleteRecursively()
        target.mkdirs()

        var done = 0L
        var lastReport = 0L
        val buffer = ByteArray(1 shl 20)
        for (i in 0 until files.length()) {
            val entry = files.getJSONObject(i)
            val path = entry.getString("path")
            val out = File(target, path)
            out.parentFile?.mkdirs()
            val tmp = File(out.path + ".part")
            assets.open("models/$path").use { input ->
                tmp.outputStream().use { output ->
                    while (true) {
                        val n = input.read(buffer)
                        if (n < 0) break
                        output.write(buffer, 0, n)
                        done += n
                        if (done - lastReport > (4 shl 20)) {
                            lastReport = done
                            onProgress(done, total)
                        }
                    }
                }
            }
            if (!tmp.renameTo(out)) throw IllegalStateException("Не удалось сохранить $path")
        }
        marker.writeText(version)
        onProgress(total, total)
        return target
    }
}
