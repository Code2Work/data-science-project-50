"""
DS-50 — Çok-belgeli SSS Botu (metadata + değerlendirme)

Senaryo: Kurgusal bir kafe "Kahve Molası" için bir SSS botu kuruyorsun. Elinde
BİRDEN ÇOK belge var ve her belge bir KATEGORİ'ye ait (Menü, Saatler, Rezervasyon,
Olanaklar, Ödeme). Bu proje DS-49'un bir adım ötesi: sadece "getir"mek değil,
1) her chunk'a METADATA (kategori) taşımak, 2) aramayı kategoriye göre FİLTRELEMEK,
3) sistemin ne kadar iyi getirdiğini ÖLÇMEK (hit-rate / MRR).

⚠️ `embed` DIŞARIDAN parametre gelir (dependency injection):
  - Gerçek kullanımda kendi modelini verirsin (README'ye bak — sentence-transformers / OpenAI).
  - Testlerde deterministik sahte fonksiyon verilir → API key GEREKMEZ.
  `embed`: metin (str) → sayı listesi (vektör). (Bu projede LLM/sor() YOK — odak retrieval + ölçüm.)

Her fonksiyonun `pass` kısmını doldur. Test: `python watch.py` veya
`pytest tests/test_question.py -v`
"""
import math


def load_belgeler():
    """
    Koda gömülü ~5 belge döndür. Her belge bir dict:
      {"baslik": str, "kategori": str, "metin": str}
    Kategoriler FARKLI ve net olsun: "Menü", "Saatler", "Rezervasyon",
    "Olanaklar", "Ödeme". Her belgenin metni kendi kategorisiyle örtüşen
    kelimeler içersin (retrieval test edilebilsin — ör. Menü belgesinde
    "kahve", "fiyat"; Saatler belgesinde "açık", "kapan").

    Returns:
        list[dict]
    """
    pass


def parcala(metin, boyut=120, overlap=20):
    """
    Metni karakter bazlı, ÜST ÜSTE BİNEN (overlap) parçalara böl.
    Her adımda `boyut` karakter al, sonra `boyut - overlap` kadar ilerle.

    Args:
        metin: str
        boyut: int — parça uzunluğu (karakter)
        overlap: int — komşu parçaların paylaştığı karakter
    Returns:
        list[str]
    """
    pass


def chunkla_belgeler(belgeler, boyut=120, overlap=20):
    """
    Her belgeyi `parcala` ile böl; her parçaya belgenin başlığını KAYNAK,
    kategorisini de METADATA olarak ekle.
    Döndürülen her eleman: {"metin": str, "kaynak": str, "kategori": str}

    Args:
        belgeler: list[dict] — load_belgeler() çıktısı
    Returns:
        list[dict]
    """
    pass


def benzerlik(v1, v2):
    """
    İki vektör arasındaki COSINE benzerliğini hesapla:
        dot(v1, v2) / (norm(v1) * norm(v2))
    Sıfır vektörde 0.0 döndür (bölme hatası olmasın).

    Returns:
        float
    """
    pass


def indeksle(chunks, embed):
    """
    Her chunk'ı embed et; chunk'a "vektor" alanı ekleyip döndür.
    Her eleman: {"metin": ..., "kaynak": ..., "kategori": ..., "vektor": embed(metin)}

    Args:
        chunks: list[dict] — chunkla_belgeler çıktısı
        embed: callable — str → list[float]
    Returns:
        list[dict]
    """
    pass


def getir(soru, index, embed, k=3, kategori=None):
    """
    Soruyu embed et, en yüksek COSINE benzerlikli ilk `k` chunk'ı döndür.
    METADATA FİLTRESİ: `kategori` verilirse (None değilse) SADECE o kategorideki
    chunk'lar arasında ara — diğer kategoriler havuza hiç girmesin.

    Args:
        soru: str
        index: list[dict] — indeksle çıktısı
        embed: callable
        k: int
        kategori: str | None — verilirse arama bu kategoriyle sınırlanır
    Returns:
        list[dict] — en benzer k chunk
    """
    pass


def degerlendir(gold, index, embed, k=3):
    """
    Retrieval kalitesini ÖLÇ. `gold`, (soru, doğru_kategori) ikililerinden oluşur.
    Her soru için `getir(soru, index, embed, k)` çağır; dönen chunk'ların
    kategorileri içinde doğru kategori var mı bak:
      - HIT: doğru kategori ilk k sonuç içinde geçiyorsa.
      - MRR: doğru kategorinin İLK göründüğü sıranın (rank) tersi (1/rank);
        hiç yoksa 0. Bulunmazsa hit de yoktur.
    Tüm sorular üzerinden ortalamaları döndür (0-1 arası):
        {"hit_rate": float, "mrr": float}

    Args:
        gold: list[tuple(str, str)] — (soru, doğru_kategori)
        index: list[dict]
        embed: callable
        k: int
    Returns:
        dict — {"hit_rate": float, "mrr": float}
    """
    pass
