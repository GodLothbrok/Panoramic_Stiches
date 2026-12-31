package id.cebongramic.app

import android.content.ClipData
import android.content.ClipboardManager
import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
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
import androidx.compose.foundation.layout.heightIn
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
import androidx.compose.material.icons.rounded.ContentCopy
import androidx.compose.material.icons.rounded.DeleteSweep
import androidx.compose.material.icons.rounded.Description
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
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import id.cebongramic.app.stitcher.ExportFormat
import id.cebongramic.app.stitcher.PanoramaEngine
import id.cebongramic.app.stitcher.ResolutionTier
import id.cebongramic.app.stitcher.StitchConfig
import id.cebongramic.app.stitcher.StitchMode
import id.cebongramic.app.stitcher.StitchOutcome
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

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

        val leftTail = Path().apply {
            moveTo(w * 0.22f, h * 0.42f)
            cubicTo(w * 0.28f, h * 0.24f, w * 0.44f, h * 0.27f, w * 0.47f, h * 0.46f)
            cubicTo(w * 0.50f, h * 0.65f, w * 0.36f, h * 0.78f, w * 0.24f, h * 0.70f)
        }
        drawPath(
            path = leftTail,
            color = Color(0xFF38BDF8),
            style = Stroke(width = strokeW, cap = StrokeCap.Round)
        )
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

        val centerTail = Path().apply {
            moveTo(w * 0.46f, h * 0.62f)
            cubicTo(w * 0.39f, h * 0.48f, w * 0.43f, h * 0.30f, w * 0.53f, h * 0.29f)
            cubicTo(w * 0.63f, h * 0.28f, w * 0.69f, h * 0.46f, w * 0.62f, h * 0.61f)
        }
        drawPath(
            path = centerTail,
            color = Color(0xFF34D399),
            style = Stroke(width = strokeW, cap = StrokeCap.Round)
        )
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

        val rightTail = Path().apply {
            moveTo(w * 0.78f, h * 0.42f)
            cubicTo(w * 0.72f, h * 0.24f, w * 0.56f, h * 0.27f, w * 0.53f, h * 0.46f)
            cubicTo(w * 0.50f, h * 0.65f, w * 0.64f, h * 0.78f, w * 0.76f, h * 0.70f)
        }
        drawPath(
            path = rightTail,
            color = Color(0xFF22D3EE),
            style = Stroke(width = strokeW, cap = StrokeCap.Round)
        )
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
    var savedLogPath by remember { mutableStateOf<String?>(null) }

    val photoPickerLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.PickMultipleVisualMedia(maxItems = 10)
    ) { uris ->
        if (uris.isNotEmpty()) {
            val remainingSlots = 10 - selectedUris.size
            if (remainingSlots > 0) {
                selectedUris.addAll(uris.take(remainingSlots))
                outcome = null
                lastSavedInfo = null
                savedLogPath = null
            } else {
                Toast.makeText(
                    context,
                    "Maksimal 10 foto sudah tercapai.",
                    Toast.LENGTH_SHORT
                ).show()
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
                        val subtitle = if (openCvReady) {
                            "OpenCV 4.10.0 • Hybrid Stitcher • Log Diagnostik"
                        } else {
                            "OpenCV Native Gagal Dimuat"
                        }
                        Text(
                            text = subtitle,
                            style = MaterialTheme.typography.labelSmall,
                            color = if (openCvReady) {
                                MaterialTheme.colorScheme.secondary
                            } else {
                                Color(0xFFF87171)
                            }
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
                                    savedLogPath = null
                                },
                                enabled = !isProcessing,
                                contentPadding = PaddingValues(horizontal = 10.dp, vertical = 4.dp)
                            ) {
                                Icon(
                                    imageVector = Icons.Rounded.DeleteSweep,
                                    contentDescription = null,
                                    modifier = Modifier.size(16.dp)
                                )
                                Spacer(Modifier.width(4.dp))
                                Text("Hapus Semua", style = MaterialTheme.typography.labelSmall)
                            }
                        }
                    }

                    Spacer(modifier = Modifier.height(10.dp))
                    val pickBtnLabel = if (selectedUris.isEmpty()) {
                        "Pilih 2–10 Foto (HEIC / JPG) dari Galeri"
                    } else {
                        "Tambah Foto (${10 - selectedUris.size} slot tersisa)"
                    }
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
                        Text(text = pickBtnLabel)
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
                                        savedLogPath = null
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

                    Text(
                        text = "Mode Jahitan:",
                        style = MaterialTheme.typography.labelMedium,
                        color = Color(0xFF94A3B8)
                    )
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        StitchMode.entries.forEach { mode ->
                            FilterChip(
                                selected = stitchMode == mode,
                                onClick = { stitchMode = mode },
                                enabled = !isProcessing,
                                label = {
                                    Text(mode.label, style = MaterialTheme.typography.labelSmall)
                                }
                            )
                        }
                    }

                    Text(
                        text = "Resolusi Input per Frame:",
                        style = MaterialTheme.typography.labelMedium,
                        color = Color(0xFF94A3B8)
                    )
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        ResolutionTier.entries.forEach { tier ->
                            FilterChip(
                                selected = resolutionTier == tier,
                                onClick = { resolutionTier = tier },
                                enabled = !isProcessing,
                                label = {
                                    Text(tier.label, style = MaterialTheme.typography.labelSmall)
                                }
                            )
                        }
                    }

                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Column(modifier = Modifier.weight(1f)) {
                            Text(
                                text = "Koreksi Horizon (Wave Correction)",
                                style = MaterialTheme.typography.bodyMedium
                            )
                            Text(
                                text = "Meluruskan lengkungan perspektif panorama lebar",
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
                            Text(
                                text = "Auto-Crop Tepian Hitam",
                                style = MaterialTheme.typography.bodyMedium
                            )
                            Text(
                                text = "Memangkas area kosong hasil proyeksi silindris otomatis",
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
                    savedLogPath = null
                    progressText = "Menyiapkan mesin CebongRamic..."
                    scope.launch {
                        outcome = PanoramaEngine.stitchUris(
                            context = context,
                            uris = selectedUris.toList(),
                            config = StitchConfig(
                                mode = stitchMode,
                                resolutionTier = resolutionTier,
                                waveCorrection = waveCorrection,
                                autoCropBorders = autoCrop
                            ),
                            onProgress = { progressText = it }
                        )
                        isProcessing = false
                    }
                },
                enabled = openCvReady && selectedUris.size >= 2 && !isProcessing,
                modifier = Modifier
                    .fillMaxWidth()
                    .height(52.dp),
                shape = RoundedCornerShape(12.dp),
                colors = ButtonDefaults.buttonColors(
                    containerColor = MaterialTheme.colorScheme.primary
                )
            ) {
                if (isProcessing) {
                    CircularProgressIndicator(
                        modifier = Modifier.size(20.dp),
                        strokeWidth = 2.5.dp,
                        color = MaterialTheme.colorScheme.onPrimary
                    )
                    Spacer(modifier = Modifier.width(10.dp))
                    Text(
                        text = progressText,
                        style = MaterialTheme.typography.labelLarge,
                        fontWeight = FontWeight.Bold,
                        color = MaterialTheme.colorScheme.onPrimary
                    )
                } else {
                    Icon(Icons.Rounded.AutoFixHigh, contentDescription = null)
                    Spacer(modifier = Modifier.width(8.dp))
                    Text(
                        text = "Susun Panorama (${selectedUris.size} Foto)",
                        style = MaterialTheme.typography.labelLarge,
                        fontWeight = FontWeight.Bold
                    )
                }
            }

            // 4. Kartu Pratinjau Hasil & Ekspor HEIC / JPEG
            outcome?.let { res ->
                Card(
                    colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
                    shape = RoundedCornerShape(14.dp)
                ) {
                    Column(
                        modifier = Modifier.padding(14.dp),
                        verticalArrangement = Arrangement.spacedBy(10.dp)
                    ) {
                        val headerText = if (res.success) {
                            "3. Hasil Render (${res.width} × ${res.height} px • ${res.elapsedMs / 1000.0} dtk)"
                        } else {
                            "3. Gagal Menyusun Panorama"
                        }
                        Text(
                            text = headerText,
                            style = MaterialTheme.typography.titleSmall,
                            fontWeight = FontWeight.SemiBold,
                            color = if (res.success) {
                                MaterialTheme.colorScheme.secondary
                            } else {
                                Color(0xFFF87171)
                            }
                        )

                        Text(
                            text = res.message,
                            style = MaterialTheme.typography.bodySmall,
                            color = Color(0xFFCBD5E1)
                        )

                        if (res.success && res.bitmap != null) {
                            Box(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .heightIn(min = 140.dp, max = 260.dp)
                                    .clip(RoundedCornerShape(10.dp))
                                    .background(Color(0xFF070B11))
                                    .border(1.dp, Color(0xFF1E293B), RoundedCornerShape(10.dp)),
                                contentAlignment = Alignment.Center
                            ) {
                                Image(
                                    bitmap = res.bitmap.asImageBitmap(),
                                    contentDescription = "Hasil Panorama CebongRamic",
                                    modifier = Modifier.fillMaxWidth(),
                                    contentScale = ContentScale.Fit
                                )
                            }

                            Text(
                                text = "Format Simpan:",
                                style = MaterialTheme.typography.labelMedium,
                                color = Color(0xFF94A3B8)
                            )
                            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                ExportFormat.entries.forEach { fmt ->
                                    FilterChip(
                                        selected = exportFormat == fmt,
                                        onClick = { exportFormat = fmt },
                                        enabled = !isSaving,
                                        label = {
                                            Text(fmt.label, style = MaterialTheme.typography.labelSmall)
                                        }
                                    )
                                }
                            }

                            Button(
                                onClick = {
                                    isSaving = true
                                    scope.launch {
                                        val saveRes = PanoramaEngine.savePanoramaToGallery(
                                            context = context,
                                            bitmap = res.bitmap,
                                            preferredFormat = exportFormat
                                        )
                                        isSaving = false
                                        lastSavedInfo = buildString {
                                            append("Tersimpan (${saveRes.actualFormat.shortLabel}):${saveRes.savedPath}")
                                            saveRes.fallbackNote?.let { append("\nCatatan: $it") }
                                        }
                                        Toast.makeText(
                                            context,
                                            "Panorama berhasil disimpan!",
                                            Toast.LENGTH_SHORT
                                        ).show()
                                    }
                                },
                                enabled = !isSaving,
                                modifier = Modifier.fillMaxWidth(),
                                shape = RoundedCornerShape(10.dp),
                                colors = ButtonDefaults.buttonColors(
                                    containerColor = MaterialTheme.colorScheme.secondary
                                )
                            ) {
                                if (isSaving) {
                                    CircularProgressIndicator(
                                        modifier = Modifier.size(18.dp),
                                        strokeWidth = 2.dp,
                                        color = Color(0xFF064E3B)
                                    )
                                    Spacer(Modifier.width(8.dp))
                                    Text(
                                        text = "Menyimpan ke Galeri...",
                                        color = Color(0xFF064E3B),
                                        fontWeight = FontWeight.Bold
                                    )
                                } else {
                                    Icon(
                                        imageVector = Icons.Rounded.SaveAlt,
                                        contentDescription = null,
                                        tint = Color(0xFF064E3B)
                                    )
                                    Spacer(Modifier.width(8.dp))
                                    Text(
                                        text = "Simpan Hasil (${exportFormat.shortLabel})",
                                        color = Color(0xFF064E3B),
                                        fontWeight = FontWeight.Bold
                                    )
                                }
                            }

                            lastSavedInfo?.let { info ->
                                Surface(
                                    shape = RoundedCornerShape(8.dp),
                                    color = Color(0xFF064E3B).copy(alpha = 0.35f),
                                    modifier = Modifier.fillMaxWidth()
                                ) {
                                    Text(
                                        text = info,
                                        modifier = Modifier.padding(10.dp),
                                        style = MaterialTheme.typography.labelSmall,
                                        color = Color(0xFF6EE7B7)
                                    )
                                }
                            }
                        }
                    }
                }

                // 5. Panel Log Diagnostik Render
                if (res.diagnosticLog.isNotBlank()) {
                    Card(
                        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
                        shape = RoundedCornerShape(14.dp)
                    ) {
                        Column(
                            modifier = Modifier.padding(14.dp),
                            verticalArrangement = Arrangement.spacedBy(10.dp)
                        ) {
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.SpaceBetween,
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                Row(verticalAlignment = Alignment.CenterVertically) {
                                    Icon(
                                        imageVector = Icons.Rounded.Description,
                                        contentDescription = null,
                                        tint = MaterialTheme.colorScheme.primary,
                                        modifier = Modifier.size(18.dp)
                                    )
                                    Spacer(Modifier.width(6.dp))
                                    Text(
                                        text = "4. Log Diagnostik Render",
                                        style = MaterialTheme.typography.titleSmall,
                                        fontWeight = FontWeight.SemiBold
                                    )
                                }
                                Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                                    OutlinedButton(
                                        onClick = {
                                            val clipboard = context.getSystemService(
                                                Context.CLIPBOARD_SERVICE
                                            ) as ClipboardManager
                                            clipboard.setPrimaryClip(
                                                ClipData.newPlainText(
                                                    "CebongRamic Render Log",
                                                    res.diagnosticLog
                                                )
                                            )
                                            Toast.makeText(
                                                context,
                                                "Log disalin ke papan klip",
                                                Toast.LENGTH_SHORT
                                            ).show()
                                        },
                                        contentPadding = PaddingValues(horizontal = 8.dp, vertical = 4.dp)
                                    ) {
                                        Icon(
                                            imageVector = Icons.Rounded.ContentCopy,
                                            contentDescription = null,
                                            modifier = Modifier.size(14.dp)
                                        )
                                        Spacer(Modifier.width(4.dp))
                                        Text("Salin Log", style = MaterialTheme.typography.labelSmall)
                                    }
                                    OutlinedButton(
                                        onClick = {
                                            scope.launch {
                                                val path = saveDiagnosticLogTxt(
                                                    context,
                                                    res.diagnosticLog
                                                )
                                                savedLogPath = path
                                                Toast.makeText(
                                                    context,
                                                    "Log disimpan: $path",
                                                    Toast.LENGTH_SHORT
                                                ).show()
                                            }
                                        },
                                        contentPadding = PaddingValues(horizontal = 8.dp, vertical = 4.dp)
                                    ) {
                                        Icon(
                                            imageVector = Icons.Rounded.SaveAlt,
                                            contentDescription = null,
                                            modifier = Modifier.size(14.dp)
                                        )
                                        Spacer(Modifier.width(4.dp))
                                        Text("Simpan .TXT", style = MaterialTheme.typography.labelSmall)
                                    }
                                }
                            }

                            Box(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .heightIn(max = 220.dp)
                                    .clip(RoundedCornerShape(8.dp))
                                    .background(Color(0xFF070B11))
                                    .border(1.dp, Color(0xFF1E293B), RoundedCornerShape(8.dp))
                                    .padding(10.dp)
                                    .verticalScroll(rememberScrollState())
                                    .horizontalScroll(rememberScrollState())
                            ) {
                                Text(
                                    text = res.diagnosticLog,
                                    fontFamily = FontFamily.Monospace,
                                    fontSize = 11.sp,
                                    lineHeight = 15.sp,
                                    color = Color(0xFF94A3B8)
                                )
                            }

                            savedLogPath?.let { path ->
                                Text(
                                    text = "Tersimpan di: $path",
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
                val optsBounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
                context.contentResolver.openInputStream(uri)?.use {
                    BitmapFactory.decodeStream(it, null, optsBounds)
                }
                val maxDim = maxOf(optsBounds.outWidth, optsBounds.outHeight)
                val sample = if (maxDim > 240) maxDim / 240 else 1
                val optsDecode = BitmapFactory.Options().apply { inSampleSize = sample }
                context.contentResolver.openInputStream(uri)?.use {
                    BitmapFactory.decodeStream(it, null, optsDecode)
                }
            } catch (_: Exception) {
                null
            }
        }
    }

    Box(
        modifier = Modifier
            .size(width = 84.dp, height = 104.dp)
            .clip(RoundedCornerShape(10.dp))
            .background(Color(0xFF0B1320))
            .border(1.dp, Color(0xFF334155), RoundedCornerShape(10.dp))
    ) {
        if (thumb != null) {
            Image(
                bitmap = thumb!!.asImageBitmap(),
                contentDescription = "Foto $index",
                modifier = Modifier.fillMaxSize(),
                contentScale = ContentScale.Crop
            )
        } else {
            Box(modifier = Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                Text(
                    text = "#$index",
                    style = MaterialTheme.typography.labelMedium,
                    color = Color(0xFF64748B)
                )
            }
        }

        Surface(
            modifier = Modifier
                .align(Alignment.TopStart)
                .padding(4.dp),
            shape = RoundedCornerShape(6.dp),
            color = Color(0xCC0F172A)
        ) {
            Text(
                text = "$index",
                modifier = Modifier.padding(horizontal = 6.dp, vertical = 2.dp),
                style = MaterialTheme.typography.labelSmall,
                fontWeight = FontWeight.Bold,
                color = Color.White
            )
        }

        if (enabled) {
            IconButton(
                onClick = onRemove,
                modifier = Modifier
                    .align(Alignment.TopEnd)
                    .padding(3.dp)
                    .size(22.dp)
                    .background(Color(0xCC7F1D1D), CircleShape)
            ) {
                Icon(
                    imageVector = Icons.Rounded.Close,
                    contentDescription = "Hapus foto $index",
                    tint = Color.White,
                    modifier = Modifier.size(14.dp)
                )
            }
        }
    }
}

private suspend fun saveDiagnosticLogTxt(
    context: Context,
    logContent: String
): String = withContext(Dispatchers.IO) {
    val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
    val fileName = "CebongRamic_Log_$stamp.txt"

    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
        val values = ContentValues().apply {
            put(MediaStore.Downloads.DISPLAY_NAME, fileName)
            put(MediaStore.Downloads.MIME_TYPE, "text/plain")
            put(
                MediaStore.Downloads.RELATIVE_PATH,
                "${Environment.DIRECTORY_DOWNLOADS}/CebongRamic"
            )
            put(MediaStore.Downloads.IS_PENDING, 1)
        }
        val uri = context.contentResolver.insert(
            MediaStore.Downloads.EXTERNAL_CONTENT_URI,
            values
        )
        if (uri != null) {
            context.contentResolver.openOutputStream(uri)?.use { out ->
                out.write(logContent.toByteArray(Charsets.UTF_8))
            }
            values.clear()
            values.put(MediaStore.Downloads.IS_PENDING, 0)
            context.contentResolver.update(uri, values, null, null)
            return@withContext "Download/CebongRamic/$fileName"
        }
    }

    val dir = File(
        Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS),
        "CebongRamic"
    )
    if (!dir.exists()) dir.mkdirs()
    val file = File(dir, fileName)
    FileOutputStream(file).use { it.write(logContent.toByteArray(Charsets.UTF_8)) }
    file.absolutePath
}
