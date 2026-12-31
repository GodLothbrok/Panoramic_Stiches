package id.cebongramic.app

import android.content.ClipData
import android.content.ClipboardManager
import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color as AndroidColor
import android.graphics.Paint
import android.graphics.Rect
import android.media.ImageWriter
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.provider.MediaStore
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Canvas as ComposeCanvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilterChip
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.graphics.createBitmap
import androidx.heifwriter.HeifWriter
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

enum class ResolutionTier(val label: String, val maxEdge: Int) {
    STANDARD("HD", 1920),
    HIGH("FHD+", 2880),
    ULTRA("Ultra HD", 3840)
}

enum class ExportFormat(val label: String, val extension: String, val mimeType: String) {
    HEIC("HEIC", "heic", "image/heic"),
    JPEG("JPEG", "jpg", "image/jpeg")
}

data class StitchConfig(
    val mode: StitchMode = StitchMode.PANORAMA,
    val resolutionTier: ResolutionTier = ResolutionTier.ULTRA,
    val exportFormat: ExportFormat = ExportFormat.HEIC,
    val waveCorrection: Boolean = true,
    val autoCrop: Boolean = true,
    val confidenceThreshold: Double = 0.6
) {
    fun toRenderConfig(): RenderConfig = RenderConfig(
        mode = mode,
        targetMaxEdge = resolutionTier.maxEdge,
        waveCorrection = waveCorrection,
        autoCrop = autoCrop,
        confidenceThreshold = confidenceThreshold
    )
}

data class StitchOutcome(
    val renderResult: RenderResult,
    val savedUri: Uri?,
    val savedFormat: ExportFormat,
    val savedDisplayName: String
)

data class UriThumbnailItem(
    val uri: Uri,
    val bitmap: Bitmap?
)

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            MaterialTheme {
                Surface(
                    modifier = Modifier.fillMaxSize(),
                    color = MaterialTheme.colorScheme.background
                ) {
                    CebongRamicScreen()
                }
            }
        }
    }
}

@Composable
private fun CebongRamicScreen() {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()

    var selectedUris by remember { mutableStateOf<List<Uri>>(emptyList()) }
    var thumbnails by remember { mutableStateOf<List<UriThumbnailItem>>(emptyList()) }
    var resolutionTier by remember { mutableStateOf(ResolutionTier.ULTRA) }
    var exportFormat by remember { mutableStateOf(ExportFormat.HEIC) }
    var stitchMode by remember { mutableStateOf(StitchMode.PANORAMA) }
    var waveCorrection by remember { mutableStateOf(true) }
    var autoCrop by remember { mutableStateOf(true) }
    var isRendering by remember { mutableStateOf(false) }
    var statusText by remember { mutableStateOf("Pilih 2-10 foto untuk mulai.") }
    var outcome by remember { mutableStateOf<StitchOutcome?>(null) }

    val pickerLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.PickMultipleVisualMedia(10)
    ) { uris: List<Uri> ->
        if (uris.isNotEmpty()) {
            selectedUris = uris.take(10)
            statusText = "${selectedUris.size} foto dipilih."
        }
    }

    LaunchedEffect(selectedUris) {
        if (selectedUris.isEmpty()) {
            thumbnails = emptyList()
            return@LaunchedEffect
        }
        thumbnails = withContext(Dispatchers.IO) {
            selectedUris.map { uri ->
                val bmp = runCatching {
                    val req = context.contentResolver.openInputStream(uri)?.use { stream ->
                        android.graphics.BitmapFactory.decodeStream(stream)
                    }
                    req?.let {
                        val scale = 180f / maxOf(it.width, it.height).coerceAtLeast(1)
                        val w = (it.width * scale).toInt().coerceAtLeast(1)
                        val h = (it.height * scale).toInt().coerceAtLeast(1)
                        Bitmap.createScaledBitmap(it, w, h, true)
                    }
                }.getOrNull()
                UriThumbnailItem(uri = uri, bitmap = bmp)
            }
        }
    }

    val currentConfig = StitchConfig(
        mode = stitchMode,
        resolutionTier = resolutionTier,
        exportFormat = exportFormat,
        waveCorrection = waveCorrection,
        autoCrop = autoCrop
    )

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        Row(
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            CebongChainEmblem(modifier = Modifier.size(44.dp))
            Column {
                Text(
                    text = "CebongRamic",
                    style = MaterialTheme.typography.headlineSmall,
                    fontWeight = FontWeight.Bold
                )
                Text(
                    text = "v2.1.0-HybridLog | ${currentConfig.resolutionTier.label} | ${currentConfig.exportFormat.label}",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            }
        }

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            Button(
                onClick = {
                    pickerLauncher.launch(
                        PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
                    )
                },
                enabled = !isRendering,
                modifier = Modifier.weight(1f)
            ) {
                Text("Pilih Foto (2-10)")
            }

            Button(
                onClick = {
                    if (selectedUris.size !in 2..10) {
                        statusText = "Pilih minimal 2 dan maksimal 10 foto."
                        return@Button
                    }
                    scope.launch {
                        isRendering = true
                        statusText = "Menjalankan pipeline..."
                        try {
                            val stitched = stitchUris(
                                context = context,
                                uris = selectedUris,
                                config = currentConfig,
                                onProgress = { msg -> statusText = msg }
                            )
                            val saved = savePanoramaToGallery(
                                context = context,
                                bitmap = stitched.bitmap,
                                preferredFormat = currentConfig.exportFormat
                            )
                            outcome = StitchOutcome(
                                renderResult = stitched,
                                savedUri = saved.uri,
                                savedFormat = saved.format,
                                savedDisplayName = saved.displayName
                            )
                            statusText = "Selesai (${stitched.pipelineUsed}) ->${saved.displayName}"
                        } catch (t: Throwable) {
                            statusText = "Gagal: ${t.message ?: t.javaClass.simpleName}"
                        } finally {
                            isRendering = false
                        }
                    }
                },
                enabled = !isRendering && selectedUris.size in 2..10,
                modifier = Modifier.weight(1f)
            ) {
                Text(if (isRendering) "Memproses..." else "Gabungkan")
            }
        }

        if (thumbnails.isNotEmpty()) {
            LazyRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                items(thumbnails, key = { item -> item.uri.toString() }) { item ->
                    val bmp = item.bitmap
                    if (bmp != null) {
                        Image(
                            bitmap = bmp.asImageBitmap(),
                            contentDescription = "Pratinjau input",
                            contentScale = ContentScale.Crop,
                            modifier = Modifier
                                .size(88.dp)
                                .clip(RoundedCornerShape(10.dp))
                        )
                    } else {
                        Box(
                            modifier = Modifier
                                .size(88.dp)
                                .clip(RoundedCornerShape(10.dp))
                                .background(MaterialTheme.colorScheme.surfaceVariant),
                            contentAlignment = Alignment.Center
                        ) {
                            Text("URI", fontSize = 12.sp)
                        }
                    }
                }
            }
        }

        Card(colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceVariant)) {
            Column(
                modifier = Modifier.padding(12.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                Text("Mode", fontWeight = FontWeight.SemiBold)
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    StitchMode.entries.forEach { mode ->
                        FilterChip(
                            selected = stitchMode == mode,
                            onClick = { stitchMode = mode },
                            label = { Text(mode.name) }
                        )
                    }
                }

                Text("Resolusi", fontWeight = FontWeight.SemiBold)
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    ResolutionTier.entries.forEach { tier ->
                        FilterChip(
                            selected = resolutionTier == tier,
                            onClick = { resolutionTier = tier },
                            label = { Text(tier.label) }
                        )
                    }
                }

                Text("Format Ekspor", fontWeight = FontWeight.SemiBold)
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    ExportFormat.entries.forEach { fmt ->
                        FilterChip(
                            selected = exportFormat == fmt,
                            onClick = { exportFormat = fmt },
                            label = { Text(fmt.label) }
                        )
                    }
                }

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text("Horizon Leveling / Wave")
                    Switch(checked = waveCorrection, onCheckedChange = { waveCorrection = it })
                }

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text("Auto-Crop Flood-Fill")
                    Switch(checked = autoCrop, onCheckedChange = { autoCrop = it })
                }
            }
        }

        Row(
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            if (isRendering) {
                CircularProgressIndicator(modifier = Modifier.size(18.dp), strokeWidth = 2.dp)
            }
            Text(text = statusText, style = MaterialTheme.typography.bodyMedium)
        }

        val currentOutcome = outcome
        if (currentOutcome != null) {
            Card {
                Column(
                    modifier = Modifier.padding(12.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    Text(
                        text = "Hasil: ${currentOutcome.renderResult.bitmap.width}x${currentOutcome.renderResult.bitmap.height} (${currentOutcome.savedFormat.label})",
                        fontWeight = FontWeight.SemiBold
                    )
                    Image(
                        bitmap = currentOutcome.renderResult.bitmap.asImageBitmap(),
                        contentDescription = "Hasil Panorama",
                        contentScale = ContentScale.Fit,
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(220.dp)
                            .clip(RoundedCornerShape(10.dp))
                    )
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        OutlinedButton(
                            onClick = {
                                val cm = context.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
                                cm.setPrimaryClip(
                                    ClipData.newPlainText("CebongRamic Log", currentOutcome.renderResult.logText)
                                )
                                Toast.makeText(context, "Log disalin", Toast.LENGTH_SHORT).show()
                            }
                        ) {
                            Text("Salin Log")
                        }
                        OutlinedButton(
                            onClick = {
                                scope.launch {
                                    val logFile = saveDiagnosticLogTxt(context, currentOutcome.renderResult.logText)
                                    Toast.makeText(context, "Log: $logFile", Toast.LENGTH_LONG).show()
                                }
                            }
                        ) {
                            Text("Simpan .TXT")
                        }
                    }
                    Box(
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(160.dp)
                            .clip(RoundedCornerShape(8.dp))
                            .background(Color(0xFF101318))
                            .horizontalScroll(rememberScrollState())
                            .verticalScroll(rememberScrollState())
                            .padding(8.dp)
                    ) {
                        Text(
                            text = currentOutcome.renderResult.logText,
                            color = Color(0xFFD5E2F2),
                            fontFamily = FontFamily.Monospace,
                            fontSize = 11.sp
                        )
                    }
                }
            }
        }

        Spacer(modifier = Modifier.height(16.dp))
    }
}

@Composable
private fun CebongChainEmblem(modifier: Modifier = Modifier) {
    ComposeCanvas(modifier = modifier) {
        val w = size.width
        val h = size.height
        val path = Path().apply {
            moveTo(w * 0.15f, h * 0.72f)
            quadraticBezierTo(w * 0.5f, h * 0.12f, w * 0.88f, h * 0.65f)
        }
        drawCircle(color = Color(0xFF1D3557), radius = minOf(w, h) * 0.48f)
        drawPath(
            path = path,
            color = Color(0xFFA8DADC),
            style = androidx.compose.ui.graphics.drawscope.Stroke(width = w * 0.09f)
        )
        drawCircle(
            color = Color(0xFFF1FAEE),
            radius = w * 0.1f,
            center = Offset(w * 0.85f, h * 0.62f)
        )
    }
}

suspend fun stitchUris(
    context: Context,
    uris: List<Uri>,
    config: StitchConfig,
    onProgress: (String) -> Unit = {}
): RenderResult = PanoramaEngine.render(
    context = context,
    uris = uris,
    config = config.toRenderConfig(),
    onProgress = onProgress
)

data class SavedMediaInfo(
    val uri: Uri?,
    val format: ExportFormat,
    val displayName: String
)

suspend fun savePanoramaToGallery(
    context: Context,
    bitmap: Bitmap,
    preferredFormat: ExportFormat = ExportFormat.HEIC
): SavedMediaInfo = withContext(Dispatchers.IO) {
    val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
    val baseName = "CebongRamic_$stamp"

    if (preferredFormat == ExportFormat.HEIC && Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
        val heicResult = trySaveHeic(context, bitmap, "$baseName.heic")
        if (heicResult != null) {
            return@withContext SavedMediaInfo(heicResult, ExportFormat.HEIC, "$baseName.heic")
        }
    }

    val jpgName = "$baseName.jpg"
    val jpgBytes = PanoramaEngine.toJpegBytes(bitmap, quality = 96)
    val jpgUri = insertMediaBytes(
        context = context,
        displayName = jpgName,
        mimeType = ExportFormat.JPEG.mimeType,
        bytes = jpgBytes
    )
    SavedMediaInfo(jpgUri, ExportFormat.JPEG, jpgName)
}

private fun trySaveHeic(context: Context, bitmap: Bitmap, displayName: String): Uri? {
    val tempFile = File(context.cacheDir, displayName)
    return try {
        val writer = HeifWriter.Builder(
            tempFile.absolutePath,
            bitmap.width,
            bitmap.height,
            HeifWriter.INPUT_MODE_BITMAP
        )
            .setQuality(92)
            .setMaxImages(1)
            .build()
        writer.start()
        writer.addBitmap(bitmap)
        writer.stop(5_000L)
        writer.close()

        val bytes = tempFile.readBytes()
        if (bytes.isEmpty()) return null
        insertMediaBytes(
            context = context,
            displayName = displayName,
            mimeType = ExportFormat.HEIC.mimeType,
            bytes = bytes
        )
    } catch (_: Throwable) {
        null
    } finally {
        tempFile.delete()
    }
}

private fun insertMediaBytes(
    context: Context,
    displayName: String,
    mimeType: String,
    bytes: ByteArray
): Uri? {
    val values = ContentValues().apply {
        put(MediaStore.MediaColumns.DISPLAY_NAME, displayName)
        put(MediaStore.MediaColumns.MIME_TYPE, mimeType)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            put(
                MediaStore.MediaColumns.RELATIVE_PATH,
                Environment.DIRECTORY_DOWNLOADS + "/CebongRamic"
            )
            put(MediaStore.MediaColumns.IS_PENDING, 1)
        }
    }
    val collection = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
        MediaStore.Downloads.EXTERNAL_CONTENT_URI
    } else {
        MediaStore.Images.Media.EXTERNAL_CONTENT_URI
    }
    val resolver = context.contentResolver
    val uri = resolver.insert(collection, values) ?: return null
    return try {
        resolver.openOutputStream(uri)?.use { out ->
            out.write(bytes)
            out.flush()
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val done = ContentValues().apply { put(MediaStore.MediaColumns.IS_PENDING, 0) }
            resolver.update(uri, done, null, null)
        }
        uri
    } catch (_: Throwable) {
        resolver.delete(uri, null, null)
        null
    }
}

suspend fun saveDiagnosticLogTxt(context: Context, logText: String): String = withContext(Dispatchers.IO) {
    val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
    val fileName = "CebongRamic_Log_$stamp.txt"
    val bytes = logText.toByteArray(Charsets.UTF_8)

    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
        val values = ContentValues().apply {
            put(MediaStore.MediaColumns.DISPLAY_NAME, fileName)
            put(MediaStore.MediaColumns.MIME_TYPE, "text/plain")
            put(
                MediaStore.MediaColumns.RELATIVE_PATH,
                Environment.DIRECTORY_DOWNLOADS + "/CebongRamic"
            )
            put(MediaStore.MediaColumns.IS_PENDING, 1)
        }
        val uri = context.contentResolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values)
        if (uri != null) {
            context.contentResolver.openOutputStream(uri)?.use { it.write(bytes) }
            context.contentResolver.update(
                uri,
                ContentValues().apply { put(MediaStore.MediaColumns.IS_PENDING, 0) },
                null,
                null
            )
            return@withContext "Download/CebongRamic/$fileName"
        }
    }

    val dir = File(
        Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS),
        "CebongRamic"
    ).apply { mkdirs() }
    val outFile = File(dir, fileName)
    FileOutputStream(outFile).use { it.write(bytes) }
    outFile.absolutePath
}
