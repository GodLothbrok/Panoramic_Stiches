package id.cebongramic.app

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Bundle
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.AddPhotoAlternate
import androidx.compose.material.icons.rounded.AutoFixHigh
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.DeleteSweep
import androidx.compose.material.icons.rounded.SaveAlt
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import id.cebongramic.app.stitcher.ExportFormat
import id.cebongramic.app.stitcher.PanoramaEngine
import id.cebongramic.app.stitcher.ResolutionTier
import id.cebongramic.app.stitcher.StitchConfig
import id.cebongramic.app.stitcher.StitchMode
import id.cebongramic.app.stitcher.StitchOutcome
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val openCvReady = PanoramaEngine.ensureInitialized()

        setContent {
            val studioColors = darkColorScheme(
                primary = Color(0xFF38BDF8),
                onPrimary = Color(0xFF082F49),
                secondary = Color(0xFF34D399),
                background = Color(0xFF0B0F17),
                surface = Color(0xFF131A26),
                surfaceVariant = Color(0xFF1E293B),
                onBackground = Color(0xFFF1F5F9),
                onSurface = Color(0xFFE2E8F0)
            )

            MaterialTheme(colorScheme = studioColors) {
                Surface(
                    modifier = Modifier.fillMaxSize(),
                    color = MaterialTheme.colorScheme.background
                ) {
                    CebongRamicScreen(openCvReady = openCvReady)
                }
            }
        }
    }
}

@Composable
fun CebongChainEmblem(modifier: Modifier = Modifier) {
    Canvas(modifier = modifier) {
        val w = size.width
        val h = size.height
        val strokeW = w * 0.068f

        // Kecebong Kiri (Cyan) melingkar ke tengah
        val leftTail = Path().apply {
            moveTo(w * 0.22f, h * 0.42f)
            cubicTo(w * 0.28f, h * 0.24f, w * 0.44f, h * 0.27f, w * 0.47f, h * 0.46f)
            cubicTo(w * 0.50f, h * 0.65f, w * 0.36f, h * 0.78f, w * 0.24f, h * 0.70f)
        }
        drawPath(leftTail, color = Color(0xFF38BDF8), style = Stroke(width = strokeW, cap = StrokeCap.Round))
        drawOval(
            color = Color(0xFF38BDF8),
            topLeft = Offset(w * 0.11f, h * 0.35f),
            size = Size(w * 0.20f, h * 0.17f)
        )
        drawCircle(
            color = Color(0xFF0B1320),
            radius = w * 0.022f,
            center = Offset(w * 0.17f, h * 0.41f)
        )

        // Kecebong Tengah (Emerald) mengait kiri dan kanan
        val centerTail = Path().apply {
            moveTo(w * 0.46f, h * 0.62f)
            cubicTo(w * 0.39f, h * 0.48f, w * 0.43f, h * 0.30f, w * 0.53f, h * 0.29f)
            cubicTo(w * 0.63f, h * 0.28f, w * 0.69f, h * 0.46f, w * 0.62f, h * 0.61f)
        }
        drawPath(centerTail, color = Color(0xFF34D399), style = Stroke(width = strokeW, cap = StrokeCap.Round))
        drawOval(
            color = Color(0xFF34D399),
            topLeft = Offset(w * 0.43f, h * 0.55f),
            size = Size(w * 0.20f, h * 0.17f)
        )
        drawCircle(
            color = Color(0xFF0B1320),
            radius = w * 0.022f,
            center = Offset(w * 0.49f, h * 0.62f)
        )

        // Kecebong Kanan (Toska) melingkar mengait rantai tengah
        val rightTail = Path().apply {
            moveTo(w * 0.78f, h * 0.42f)
            cubicTo(w * 0.72f, h * 0.24f, w * 0.56f, h * 0.27f, w * 0.53f, h * 0.46f)
            cubicTo(w * 0.50f, h * 0.65f, w * 0.64f, h * 0.78f, w * 0.76f, h * 0.70f)
        }
        drawPath(rightTail, color = Color(0xFF22D3EE), style = Stroke(width = strokeW, cap = StrokeCap.Round))
        drawOval(
            color = Color(0xFF22D3EE),
            topLeft = Offset(w * 0.69f, h * 0.35f),
            size = Size(w * 0.20f, h * 0.17f)
        )
        drawCircle(
            color = Color(0xFF0B1320),
            radius = w * 0.022f,
            center = Offset(w * 0.83f, h * 0.41f)
        )
    }
}

@Composable
fun CebongRamicScreen(openCvReady: Boolean) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()

    val selectedUris = remember { mutableStateListOf<Uri>() }
    var stitchMode by remember { mutableStateOf(StitchMode.PANORAMA) }
    var resolutionTier by remember { mutableStateOf(ResolutionTier.BALANCED) }
    var waveCorrection by remember { mutableStateOf(true) }
    var autoCrop by remember { mutableStateOf(true) }
    var exportFormat by remember { mutableStateOf(ExportFormat.HEIC) }

    var isProcessing by remember { mutableStateOf(false) }
    var progressText by remember { mutableStateOf("") }
    var outcome by remember { mutableStateOf<StitchOutcome?>(null) }
    var isSaving by remember { mutableStateOf(false) }
    var lastSavedInfo by remember { mutableStateOf<String?>(null) }

    val photoPickerLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.PickMultipleVisualMedia(maxItems = 10)
    ) { uris ->
        if (uris.isNotEmpty()) {
            val remainingSlots = 10 - selectedUris.size
            if (remainingSlots > 0) {
                selectedUris.addAll(uris.take(remainingSlots))
                outcome = null
                lastSavedInfo = null
            } else {
                Toast.makeText(context, "Maksimal 10 foto sudah tercapai.", Toast.LENGTH_SHORT).show()
            }
        }
    }

    Scaffold(
        topBar = {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .background(MaterialTheme.colorScheme.surface)
                    .padding(horizontal = 16.dp, vertical = 14.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Box(
                        modifier = Modifier
                            .size(40.dp)
                            .clip(RoundedCornerShape(10.dp))
                            .background(Color(0xFF0B1320))
                            .border(1.dp, Color(0xFF1E3A5F), RoundedCornerShape(10.dp)),
                        contentAlignment = Alignment.Center
                    ) {
                        CebongChainEmblem(modifier = Modifier.size(34.dp))
                    }
                    Spacer(modifier = Modifier.width(10.dp))
                    Column {
                        Text(
                            text = "CebongRamic",
                            style = MaterialTheme.typography.titleMedium,
                            fontWeight = FontWeight.Bold
                        )
                        Text(
                            text = if (openCvReady) "OpenCV 4.10.0 • HEIC & JPEG • Maks. 10 Foto"
                            else "OpenCV Native Gagal Dimuat",
                            style = MaterialTheme.typography.labelSmall,
                            color = if (openCvReady) MaterialTheme.colorScheme.secondary else Color(0xFFF87171)
                        )
                    }
                }
                Surface(
                    shape = RoundedCornerShape(8.dp),
                    color = MaterialTheme.colorScheme.surfaceVariant
                ) {
                    Text(
                        text = "${selectedUris.size}/10 Foto",
                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp),
                        style = MaterialTheme.typography.labelMedium,
                        fontWeight = FontWeight.SemiBold,
                        color = MaterialTheme.colorScheme.primary
                    )
                }
            }
        }
    ) { innerPadding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPadding)
                .verticalScroll(rememberScrollState())
                .padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(14.dp)
        ) {
            // 1. Kartu Pemilihan Foto
            Card(
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
                shape = RoundedCornerShape(14.dp)
            ) {
                Column(modifier = Modifier.padding(14.dp)) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Text(
                            text = "1. Antrean Foto HEIC / JPEG (Overlap 25–35%)",
                            style = MaterialTheme.typography.titleSmall,
                            fontWeight = FontWeight.SemiBold
                        )
                        if (selectedUris.isNotEmpty()) {
                            OutlinedButton(
                                onClick = {
                                    selectedUris.clear()
                                    outcome = null
                                    lastSavedInfo = null
                                },
                                enabled = !isProcessing,
                                contentPadding = PaddingValues(horizontal = 10.dp, vertical = 4.dp)
                            ) {
                                Icon(Icons.Rounded.DeleteSweep, contentDescription = null, modifier = Modifier.size(16.dp))
                                Spacer(Modifier.width(4.dp))
                                Text("Hapus Semua", style = MaterialTheme.typography.labelSmall)
                            }
                        }
                    }

                    Spacer(modifier = Modifier.height(10.dp))

                    Button(
                        onClick = {
                            photoPickerLauncher.launch(
                                PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
                            )
                        },
                        enabled = !isProcessing && selectedUris.size < 10,
                        modifier = Modifier.fillMaxWidth(),
                        shape = RoundedCornerShape(10.dp)
                    ) {
                        Icon(Icons.Rounded.AddPhotoAlternate, contentDescription = null)
                        Spacer(modifier = Modifier.width(8.dp))
                        Text(
                            text = if (selectedUris.isEmpty()) "Pilih 2–10 Foto (HEIC / JPG) dari Galeri"
                            else "Tambah Foto (${10 - selectedUris.size} slot tersisa)"
                        )
                    }

                    if (selectedUris.isNotEmpty()) {
                        Spacer(modifier = Modifier.height(12.dp))
                        LazyRow(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                            itemsIndexed(selectedUris) { idx, uri ->
                                UriThumbnailItem(
                                    uri = uri,
                                    index = idx + 1,
                                    enabled = !isProcessing,
                                    onRemove = {
                                        selectedUris.removeAt(idx)
                                        outcome = null
                                        lastSavedInfo = null
                                    }
                                )
                            }
                        }
                    }
                }
            }

            // 2. Pengaturan Mesin Stitching
            Card(
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
                shape = RoundedCornerShape(14.dp)
            ) {
                Column(
                    modifier = Modifier.padding(14.dp),
                    verticalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    Text(
                        text = "2. Parameter Proyeksi & Koreksi Distorsi",
                        style = MaterialTheme.typography.titleSmall,
                        fontWeight = FontWeight.SemiBold
                    )

                    Text("Mode Jahitan:", style = MaterialTheme.typography.labelMedium, color = Color(0xFF94A3B8))
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        StitchMode.entries.forEach { mode ->
                            FilterChip(
                                selected = stitchMode == mode,
                                onClick = { stitchMode = mode },
                                enabled = !isProcessing,
                                label = { Text(mode.label, style = MaterialTheme.typography.labelSmall) }
                            )
                        }
                    }

                    Text("Resolusi Input per Frame:", style = MaterialTheme.typography.labelMedium, color = Color(0xFF94A3B8))
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        ResolutionTier.entries.forEach { tier ->
                            FilterChip(
                                selected = resolutionTier == tier,
                                onClick = { resolutionTier = tier },
                                enabled = !isProcessing,
                                label = { Text(tier.label, style = MaterialTheme.typography.labelSmall) }
                            )
                        }
                    }

                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Column(modifier = Modifier.weight(1f)) {
                            Text("Koreksi Horizon (Wave Correction)", style = MaterialTheme.typography.bodyMedium)
                            Text(
                                "Meluruskan lengkungan perspektif panorama lebar",
                                style = MaterialTheme.typography.labelSmall,
                                color = Color(0xFF94A3B8)
                            )
                        }
                        Switch(
                            checked = waveCorrection,
                            onCheckedChange = { waveCorrection = it },
                            enabled = !isProcessing
                        )
                    }

                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Column(modifier = Modifier.weight(1f)) {
                            Text("Auto-Crop Tepian Hitam", style = MaterialTheme.typography.bodyMedium)
                            Text(
                                "Memangkas area kosong hasil proyeksi silindris otomatis",
                                style = MaterialTheme.typography.labelSmall,
                                color = Color(0xFF94A3B8)
                            )
                        }
                        Switch(
                            checked = autoCrop,
                            onCheckedChange = { autoCrop = it },
                            enabled = !isProcessing
                        )
                    }
                }
            }

            // 3. Tombol Eksekusi Utama
            Button(
                onClick = {
                    isProcessing = true
                    outcome = null
                    lastSavedInfo = null
                    progressText = "Menyiapkan mesin CebongRamic..."
                    scope.launch {
                        val res = PanoramaEngine.stitchUris(
                            context = context,
                            uris = selectedUris.toList(),
                            config = StitchConfig(
                                mode = stitchMode,
                                resolutionTier = resolutionTier,
                                waveCorrection = waveCorrection,
                                autoCropBorders = autoCrop
                            ),
                            onProgress = { status ->
                                progressText = status
                            }
                        )
                        outcome = res
                        isProcessing = false
                    }
                },
                enabled = openCvReady && selectedUris.size >= 2 && !isProcessing,
                modifier = Modifier
                    .fillMaxWidth()
                    .height(52.dp),
                shape = RoundedCornerShape(12.dp),
                colors = ButtonDefaults.buttonColors(
                    containerColor = MaterialTheme.colorScheme.secondary,
                    contentColor = Color(0xFF064E3B)
                )
            ) {
                if (isProcessing) {
                    CircularProgressIndicator(
                        modifier = Modifier.size(20.dp),
                        strokeWidth = 2.5.dp,
                        color = Color(0xFF064E3B)
                    )
                    Spacer(modifier = Modifier.width(10.dp))
                    Text("Merangkai Panorama...", fontWeight = FontWeight.Bold)
                } else {
                    Icon(Icons.Rounded.AutoFixHigh, contentDescription = null)
                    Spacer(modifier = Modifier.width(8.dp))
                    Text(
                        text = "Gabungkan ${selectedUris.size} Foto Menjadi Panorama",
                        fontWeight = FontWeight.Bold
                    )
                }
            }

            if (isProcessing && progressText.isNotEmpty()) {
                Text(
                    text = progressText,
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.primary
                )
            }

            // 4. Kartu Hasil, Pilihan Format Export (HEIC / JPEG) & Pratinjau Panorama
            outcome?.let { result ->
                Card(
                    colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
                    shape = RoundedCornerShape(14.dp)
                ) {
                    Column(
                        modifier = Modifier.padding(14.dp),
                        verticalArrangement = Arrangement.spacedBy(10.dp)
                    ) {
                        Text(
                            text = if (result.success) "Hasil Panorama CebongRamic" else "Status Penggabungan",
                            style = MaterialTheme.typography.titleSmall,
                            fontWeight = FontWeight.Bold,
                            color = if (result.success) MaterialTheme.colorScheme.secondary else Color(0xFFF87171)
                        )

                        Text(
                            text = result.message,
                            style = MaterialTheme.typography.bodySmall,
                            color = Color(0xFFCBD5E1)
                        )

                        result.bitmap?.let { panoBmp ->
                            Box(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .height(220.dp)
                                    .clip(RoundedCornerShape(10.dp))
                                    .background(Color.Black)
                                    .horizontalScroll(rememberScrollState()),
                                contentAlignment = Alignment.CenterStart
                            ) {
                                Image(
                                    bitmap = panoBmp.asImageBitmap(),
                                    contentDescription = "Hasil Panorama",
                                    contentScale = ContentScale.FillHeight,
                                    modifier = Modifier.height(220.dp)
                                )
                            }

                            Text(
                                text = "Geser gambar ke kiri/kanan untuk memeriksa detail sambungan.",
                                style = MaterialTheme.typography.labelSmall,
                                color = Color(0xFF94A3B8)
                            )

                            Text(
                                text = "Format Export:",
                                style = MaterialTheme.typography.labelMedium,
                                color = Color(0xFF94A3B8)
                            )
                            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                ExportFormat.entries.forEach { fmt ->
                                    FilterChip(
                                        selected = exportFormat == fmt,
                                        onClick = { exportFormat = fmt },
                                        enabled = !isSaving,
                                        label = { Text(fmt.label, style = MaterialTheme.typography.labelSmall) }
                                    )
                                }
                            }

                            Button(
                                onClick = {
                                    isSaving = true
                                    scope.launch {
                                        val saveRes = PanoramaEngine.savePanoramaToGallery(
                                            context = context,
                                            bitmap = panoBmp,
                                            format = exportFormat
                                        )
                                        isSaving = false
                                        saveRes.onSuccess { info ->
                                            val note = info.fallbackNote?.let { "\n($it)" } ?: ""
                                            val summary = "Tersimpan [${info.actualFormat.shortLabel}]: ${info.savedPath}$note"
                                            lastSavedInfo = summary
                                            Toast.makeText(
                                                context,
                                                summary,
                                                Toast.LENGTH_LONG
                                            ).show()
                                        }.onFailure { err ->
                                            Toast.makeText(
                                                context,
                                                "Gagal menyimpan: ${err.localizedMessage}",
                                                Toast.LENGTH_LONG
                                            ).show()
                                        }
                                    }
                                },
                                enabled = !isSaving,
                                modifier = Modifier.fillMaxWidth(),
                                shape = RoundedCornerShape(10.dp)
                            ) {
                                Icon(Icons.Rounded.SaveAlt, contentDescription = null)
                                Spacer(modifier = Modifier.width(8.dp))
                                Text(
                                    if (isSaving) "Menyimpan ${exportFormat.shortLabel}..."
                                    else "Simpan ke Galeri (${exportFormat.shortLabel})"
                                )
                            }

                            lastSavedInfo?.let { savedText ->
                                Text(
                                    text = savedText,
                                    style = MaterialTheme.typography.labelSmall,
                                    color = MaterialTheme.colorScheme.secondary
                                )
                            }
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun UriThumbnailItem(
    uri: Uri,
    index: Int,
    enabled: Boolean,
    onRemove: () -> Unit
) {
    val context = LocalContext.current
    var thumb by remember(uri) { mutableStateOf<Bitmap?>(null) }

    LaunchedEffect(uri) {
        thumb = withContext(Dispatchers.IO) {
            try {
                val opts = BitmapFactory.Options().apply { inSampleSize = 8 }
                context.contentResolver.openInputStream(uri)?.use { stream ->
                    BitmapFactory.decodeStream(stream, null, opts)
                }
            } catch (_: Exception) {
                null
            }
        }
    }

    Box(
        modifier = Modifier
            .size(86.dp)
            .clip(RoundedCornerShape(10.dp))
            .background(Color(0xFF1E293B))
            .border(1.dp, Color(0xFF334155), RoundedCornerShape(10.dp))
    ) {
        thumb?.let { bmp ->
            Image(
                bitmap = bmp.asImageBitmap(),
                contentDescription = "Foto $index",
                contentScale = ContentScale.Crop,
                modifier = Modifier.fillMaxSize()
            )
        }

        Surface(
            modifier = Modifier
                .align(Alignment.TopStart)
                .padding(4.dp),
            shape = CircleShape,
            color = Color(0xCC0F172A)
        ) {
            Text(
                text = "$index",
                modifier = Modifier.padding(horizontal = 6.dp, vertical = 2.dp),
                style = MaterialTheme.typography.labelSmall,
                color = Color.White,
                fontWeight = FontWeight.Bold
            )
        }

        if (enabled) {
            IconButton(
                onClick = onRemove,
                modifier = Modifier
                    .align(Alignment.TopEnd)
                    .size(24.dp)
                    .padding(2.dp)
                    .background(Color(0xCC991B1B), CircleShape)
            ) {
                Icon(
                    imageVector = Icons.Rounded.Close,
                    contentDescription = "Hapus",
                    tint = Color.White,
                    modifier = Modifier.size(14.dp)
                )
            }
        }
    }
}
