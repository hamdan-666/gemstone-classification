"""Seluruh teks dan data deskriptif yang tampil di aplikasi.

Edit isi file ini untuk mengubah penjelasan tanpa menyentuh logika app.py.
Angka performa (akurasi, confusion matrix) tetap berada di EVALUATION pada app.py.
"""

# --------------------------- Beranda ---------------------------
PURPOSE = (
    "Gemstone AI membantu mengenali jenis batu akik dari sebuah foto. Sistem menganalisis "
    "warna dan tekstur permukaan batu, lalu memprediksi apakah batu tersebut termasuk "
    "<b>Bacan</b>, <b>Garut</b>, atau <b>Sungai Dareh</b>, lengkap dengan tingkat keyakinannya."
)

NOT_FOR = (
    "Sistem ini adalah alat bantu berbasis citra. Ia tidak menggantikan uji gemologi di "
    "laboratorium, dan tidak menilai keaslian maupun harga batu."
)

HOW_TO_USE = [
    ("Unggah foto", "Pilih foto batu akik di menu Klasifikasi."),
    ("Periksa area batu", "Pastikan hasil segmentasi ROI benar-benar menangkap batu."),
    ("Klasifikasikan", "Klik tombol klasifikasi untuk menjalankan ekstraksi fitur dan prediksi."),
    ("Baca hasil", "Lihat kelas prediksi dan catatan interpretasinya."),
]

# Deskripsi
CLASS_PROFILES = [
    {
        "name": "Bacan",
        "img": "bacan.jpg",
        "origin": "Pulau Bacan, Kabupaten Halmahera Selatan, Maluku Utara",
        "colors": "Hijau kebiruan, hijau tua, hingga jernih atau transparan",
        "desc": (
            "Ciri utamanya adalah kemampuan berubah warna atau kejernihan seiring waktu, "
            "yang dikenal sebagai proses “hidup”. Perubahan ini terjadi secara alami karena "
            "kandungan mineralnya menyesuaikan diri dengan lingkungan, seperti paparan "
            "cahaya dan suhu."
        ),
        "note": "",
    },
    {
        "name": "Garut",
        "img": "garut.jpg",
        "origin": "Garut, Jawa Barat",
        "colors": "Hijau pekat dengan tingkat kejernihan yang cukup baik.",
        "desc": (
            "Dikenal memiliki keragaman jenis dan menjadi komoditas unggulan daerah. "
            "Kekhasannya ada pada pola alami dan warna yang unik, yang dipengaruhi "
            "komposisi mineral dan kondisi geologi saat pembentukannya. Jenis yang paling "
            "dikenal adalah akik hijau garut, berwarna pekat dengan kejernihan cukup baik."
        ),
        "note": "Kelas dengan variasi warna paling beragam",
    },
    {
        "name": "Sungai Dareh",
        "img": "dareh.jpg",
        "origin": "Kabupaten Dharmasraya, Sumatera Barat",
        "colors": "Hijau muda hingga hijau tua",
        "desc": (
            "Dikenal karena warna hijau khas dan kejernihannya, sehingga sering disebut "
            "batu “lumut”. Kerap disertai serat atau inklusi alami. Populer sebagai batu "
            "cincin, dengan nilai jual yang ditentukan oleh kejernihan, keseragaman warna, "
            "dan minimnya cacat."
        ),
        "note": "",
    },
]

# --------------------------- Klasifikasi ---------------------------
PHOTO_TIPS = [
    ("Batu di tengah foto",
     "Sistem hanya menganalisis area lingkaran di tengah gambar. Letakkan batu tepat di tengah bingkai."),
    ("Pencahayaan merata",
     "Hindari bayangan keras dan pantulan cahaya (silau) pada permukaan batu."),
    ("Latar polos dan kontras",
     "Gunakan latar putih atau abu-abu. Latar berwarna hijau atau biru dapat ikut terdeteksi sebagai batu."),
    ("Satu batu per foto",
     "Foto satu batu dengan fokus tajam agar warna dan teksturnya terbaca jelas."),
]

ROI_CAPTION = (
    "Area hitam adalah latar yang dibuang. Hanya area batu di dalam lingkaran tengah "
    "gambar yang dianalisis pada tahap berikutnya."
)

SEGMENTATION_FAILED = (
    "**Area batu tidak terdeteksi.** Penyebab yang umum: warna dominan batu di luar rentang "
    "hijau hingga biru yang dikenali sistem (misalnya batu yang didominasi cokelat, krem, atau "
    "kekuningan), batu tidak berada di tengah foto, latar berwarna hijau atau biru, atau foto "
    "terlalu gelap atau terlalu terang. Coba foto ulang dengan latar polos dan batu di tengah "
    "bingkai."
)

DISCLAIMER = (
    "Hasil ini adalah prediksi berbasis citra (warna dan tekstur), bukan hasil uji "
    "laboratorium."
)

# --------------------------- Evaluasi Model ---------------------------
DATASET = {
    "collected": 450,
    "total": 448,                      # berhasil diproses (setelah segmentasi)
    "failed": 2,
    "failed_files": ["garut (44).jpg", "garut (46).jpg"],
    "per_class": {"Bacan": 150, "Garut": 148, "Sungai Dareh": 150},
    "train": 358,                      # 448 - 90
    "test": 90,
    "train_per_class": {"Bacan": 120, "Garut": 118, "Sungai Dareh": 120},
    "test_per_class": 30,
    "split": "80 : 20",
}

# CV accuracy 5-fold, parameter default (C=1, gamma=scale)
KERNELS = [
    ("Linear", 0.8297),
    ("Polynomial", 0.8072),
    ("RBF", 0.8379),
    ("Sigmoid", 0.7346),
]

GRIDSEARCH = {
    "kernel": "RBF",
    "C": 1,
    "gamma": 0.01,
    "folds": 5,
    "candidates": 16,
    "fits": 80,
    "best_cv": 0.8491,
}

METRIC_GLOSSARY = [
    ("Accuracy", "Dari seluruh citra uji, berapa persen yang ditebak benar."),
    ("Precision", "Dari semua citra yang ditebak sebagai kelas X, berapa persen yang benar-benar X."),
    ("Recall", "Dari semua citra X yang sebenarnya, berapa persen yang berhasil dikenali."),
    ("F1-score", "Rata-rata harmonik precision dan recall; tinggi hanya jika keduanya tinggi."),
    ("Support", "Jumlah citra uji pada kelas tersebut."),
    ("Cross-validation", "Pengujian berulang pada pembagian data yang berbeda untuk mengecek kestabilan model."),
    ("Confusion matrix", "Tabel yang membandingkan kelas sebenarnya (baris) dengan tebakan model (kolom)."),
]

# --------------------------- Tentang Sistem ---------------------------
BACKGROUND = (
    "Batu akik memiliki nilai budaya dan ekonomi di Indonesia. Pengenalan jenisnya biasanya "
    "dilakukan lewat pengamatan visual yang bergantung pada pengalaman, sehingga dapat "
    "bersifat subjektif. Penelitian ini membangun sistem klasifikasi otomatis untuk tiga "
    "jenis batu akik (Bacan, Garut, dan Sungai Dareh) berdasarkan karakteristik warna (HSV) "
    "dan tekstur (GLCM) dengan algoritma Support Vector Machine."
)

WHY_HSV = (
    "Warna adalah ciri visual utama pembeda batu akik. HSV memisahkan warna itu sendiri "
    "(Hue) dan kemurniannya (Saturation) dari tingkat terang-gelap (Value), sehingga lebih "
    "dekat dengan cara manusia menilai warna. Kanal Value tidak dipakai agar fitur tidak "
    "terlalu dipengaruhi pencahayaan."
)

WHY_GLCM = (
    "Tekstur menggambarkan pola permukaan seperti serat, inklusi, dan kehalusan. GLCM "
    "menghitung seberapa sering pasangan piksel dengan tingkat keabuan tertentu "
    "bersebelahan, lalu meringkasnya menjadi Contrast, Correlation, Energy, dan "
    "Homogeneity pada empat arah."
)

FLOW_STEPS = [
    "Citra batu", "Segmentasi ROI", "48 fitur (HSV + GLCM)",
    "Standardisasi", "Klasifikasi SVM", "Kelas prediksi",
]

TECH_DETAILS = [
    "**Segmentasi:** citra diubah ke 128 × 128 piksel, Gaussian Blur 5 × 5, lalu konversi ke HSV.",
    "**Threshold HSV:** batas bawah [35, 50, 0] dan batas atas [110, 255, 255] (hijau hingga biru).",
    "**Perbaikan mask:** morphological opening dan closing (kernel 3 × 3), lalu contour terbesar dan convex hull.",
    "**Pembatas area:** lingkaran di tengah gambar dengan jari-jari 35% dari sisi terpendek.",
    "**Fitur warna (32):** histogram Hue 16 bin dan Saturation 16 bin pada area ROI.",
    "**Fitur tekstur (16):** GLCM 16 level keabuan, jarak 1 piksel, sudut 0°, 45°, 90°, 135°; properti Contrast, Correlation, Energy, Homogeneity.",
    "**Standardisasi:** StandardScaler yang dilatih pada data latih.",
    "**Model:** SVM kernel RBF dengan C = 1 dan gamma = 0,01 hasil GridSearch.",
]

LIMITATIONS = [
    ("Hanya tiga kelas",
     "Foto batu lain, atau benda yang bukan batu, tetap akan digolongkan ke salah satu dari tiga kelas. Sistem tidak bisa menjawab “bukan batu akik”."),
    ("Warna antar kelas berdekatan",
     "Ketiga batu umumnya berwarna pada rentang hue hijau hingga biru yang berdekatan, sehingga histogram HSV-nya dapat saling tumpang tindih. Garut berada di antara karakteristik warna Bacan dan Sungai Dareh, sehingga paling sering tertukar dengan keduanya."),
    ("Segmentasi berbasis warna dan otomatis",
     "Hanya piksel dengan hue 35-110 (hijau hingga biru) dan saturasi cukup yang ditangkap. Batu yang didominasi cokelat, krem, atau kekuningan gagal tersegmentasi, seperti yang terjadi pada dua citra Garut. Karena prosesnya otomatis tanpa koreksi manual, hasil segmentasi tidak selalu sempurna."),
    ("Kondisi pengambilan gambar",
     "Perbedaan pencahayaan, sudut kamera, dan jarak pengambilan dapat mengubah nilai fitur HSV secara signifikan meskipun batunya sama, dan memperbesar kemungkinan tumpang tindih antar kelas."),
    ("Posisi objek",
     "Area analisis dibatasi lingkaran di tengah gambar, sehingga batu yang berada di pinggir foto dapat terpotong atau terlewat."),
    ("Dataset terbatas",
     "Dataset berisi 448 foto yang berhasil diproses (Bacan 150, Garut 148, Sungai Dareh 150) dengan 90 citra uji. Performa pada foto dari kamera, latar, atau pencahayaan yang sangat berbeda belum teruji."),
    ("Foto yang gagal disegmentasi",
     "Dua dari 450 foto yang dikumpulkan (keduanya Garut) dikeluarkan dari dataset. Angka performa hanya mencerminkan foto yang berhasil disegmentasi. Pada penggunaan nyata, foto serupa akan memicu peringatan segmentasi gagal, bukan prediksi."),
    ("Bukan uji laboratorium",
     "Prediksi hanya berdasar penampakan visual. Sistem tidak menilai keaslian, kualitas, maupun harga batu."),
]

FAILURE_ANALYSIS = {
    "intro": "Dua citra Garut (Garut 44 dan Garut 46) gagal disegmentasi dengan pola yang serupa:",
    "steps": [
        "**Threshold HSV:** hanya sejumlah kecil piksel yang terdeteksi sebagai objek, berupa titik-titik kecil di sekitar batu. Area batu secara keseluruhan tidak dikenali.",
        "**Opening:** seluruh titik kecil ikut terhapus, sehingga mask kosong (semua piksel bernilai 0) sampai tahap ROI akhir.",
        "**ROI akhir:** hanya citra hitam tanpa informasi warna batu, sehingga fitur tidak dapat diekstraksi.",
    ],
    "cause": (
        "**Penyebab utama:** batu pada kedua citra didominasi warna cokelat, krem, dan kekuningan, "
        "sedangkan hijau kebiruan hanya muncul pada sebagian kecil area di tepi batu. Akibatnya "
        "sebagian besar piksel memiliki hue di luar rentang 35-110 (hijau hingga biru) yang menjadi "
        "acuan threshold."
    ),
    "scope": (
        "Kedua citra dikeluarkan dari dataset. Di aplikasi, bila segmentasi menghasilkan mask "
        "kosong, sistem menampilkan peringatan dan tidak melakukan prediksi."
    ),
}

GLOSSARY = [
    ("ROI (Region of Interest)", "Bagian gambar yang dianalisis; di sini hanya area batu."),
    ("HSV", "Ruang warna dengan tiga kanal: Hue (jenis warna), Saturation (kemurnian), Value (terang-gelap)."),
    ("Histogram", "Grafik sebaran: berapa banyak piksel pada setiap rentang nilai."),
    ("GLCM", "Gray Level Co-occurrence Matrix, matriks yang mencatat pasangan tingkat keabuan piksel bertetangga untuk mengukur tekstur."),
    ("Contrast", "Seberapa besar perbedaan keabuan antar piksel bertetangga; tinggi pada tekstur kasar."),
    ("Correlation", "Seberapa teratur hubungan keabuan antar piksel bertetangga."),
    ("Energy", "Ukuran keseragaman tekstur; tinggi bila polanya berulang dan seragam."),
    ("Homogeneity", "Seberapa dekat nilai keabuan piksel bertetangga; tinggi pada permukaan halus."),
    ("SVM", "Support Vector Machine, algoritma yang mencari batas pemisah terbaik antar kelas."),
    ("Kernel RBF", "Fungsi yang memungkinkan SVM membuat batas pemisah yang melengkung (tidak harus garis lurus)."),
    ("C dan gamma", "Parameter SVM: C mengatur toleransi kesalahan, gamma mengatur seberapa jauh pengaruh satu data latih."),
    ("StandardScaler", "Menyamakan skala semua fitur (rata-rata 0, simpangan baku 1) sebelum masuk ke SVM."),
    ("GridSearch", "Mencoba banyak kombinasi parameter secara sistematis untuk menemukan yang terbaik."),
]

PENELITI = {
    "Dibuat Oleh ":"Hamdan Fauzi",
    "Pada ":"Agustus 2026",
}
