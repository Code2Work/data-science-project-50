import pytest
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from tasks.task_manager import (
    load_belgeler, parcala, chunkla_belgeler, benzerlik,
    indeksle, getir, degerlendir,
)


# ──────────────────────────────────────────────────────
# MOCK embed — deterministik, key gerektirmez.
# Gerçek projede: embed = sentence-transformers/OpenAI (README).
# fake_embed: anahtar-kelime tabanlı sayım vektörü (anlamca yakın metin → yakın vektör).
# Bu projede sor()/llm YOK — odak retrieval + metadata filtre + değerlendirme.
# ──────────────────────────────────────────────────────
VOCAB = ["menü", "kahve", "fiyat", "saat", "açık", "kapan",
         "rezervasyon", "masa", "wifi", "otopark", "ödeme", "kart"]


def fake_embed(metin):
    s = metin.lower()
    return [float(s.count(w)) for w in VOCAB]


# Küçük gold set — (soru, doğru_kategori). degerlendir bunu ölçer.
GOLD = [
    ("Menüde hangi kahve çeşitleri var ve fiyat nedir?", "Menü"),
    ("Kafe saat kaçta açık ve ne zaman kapanır?", "Saatler"),
    ("Masa rezervasyonu nasıl yapılır?", "Rezervasyon"),
    ("Wifi ve otopark var mı?", "Olanaklar"),
    ("Kart ile ödeme yapabilir miyim?", "Ödeme"),
]


@pytest.fixture(scope="module")
def belgeler():
    return load_belgeler()


@pytest.fixture(scope="module")
def index(belgeler):
    return indeksle(chunkla_belgeler(belgeler, 120, 20), fake_embed)


# 0. Belgeler — kategori dahil, başlıklar benzersiz
def test_load_belgeler(belgeler):
    assert isinstance(belgeler, list) and len(belgeler) >= 4
    assert all(set(b.keys()) >= {"baslik", "kategori", "metin"} for b in belgeler)
    basliklar = {b["baslik"] for b in belgeler}
    assert len(basliklar) == len(belgeler)          # başlıklar benzersiz
    kategoriler = {b["kategori"] for b in belgeler}
    assert len(kategoriler) >= 4                     # kategoriler farklı


# 1. parcala — overlap'li bölme
def test_parcala_temel():
    metin = "a" * 250
    parcalar = parcala(metin, 100, 20)
    assert all(len(p) <= 100 for p in parcalar)
    assert len(parcalar) >= 3
    assert sum(len(p) for p in parcalar) > len(metin)   # overlap → tekrar


def test_parcala_kisa():
    assert parcala("kısa", 100, 20) == ["kısa"]


# 2. chunkla_belgeler — kaynak + kategori ekli
def test_chunkla_belgeler(belgeler):
    chunks = chunkla_belgeler(belgeler, 120, 20)
    assert len(chunks) >= len(belgeler)
    assert all(set(c.keys()) == {"metin", "kaynak", "kategori"} for c in chunks)
    assert {c["kaynak"] for c in chunks} == {b["baslik"] for b in belgeler}
    assert {c["kategori"] for c in chunks} == {b["kategori"] for b in belgeler}


# 3. benzerlik — cosine
def test_benzerlik():
    assert abs(benzerlik([1, 0], [1, 0]) - 1.0) < 1e-6      # aynı
    assert abs(benzerlik([1, 0], [0, 1]) - 0.0) < 1e-6      # dik
    assert benzerlik([0, 0], [1, 1]) == 0.0                 # sıfır vektör
    assert benzerlik([1, 1], [2, 2]) > 0.99                 # aynı yön


# 4. indeksle — vektör ekli
def test_indeksle(index):
    assert all("vektor" in c for c in index)
    assert all(len(c["vektor"]) == len(VOCAB) for c in index)


# 5. getir — doğru kategori #1 gelir (anlamsal)
def test_getir_menu(index):
    top = getir("kahve menüsü fiyat listesi", index, fake_embed, k=1)
    assert top[0]["kategori"] == "Menü"


def test_getir_rezervasyon(index):
    top = getir("masa rezervasyonu yaptırmak istiyorum", index, fake_embed, k=1)
    assert top[0]["kategori"] == "Rezervasyon"


def test_getir_k(index):
    assert len(getir("kahve", index, fake_embed, k=3)) == 3


# 6. getir — metadata (kategori) FİLTRESİ
def test_getir_kategori_filtresi(index):
    sonuc = getir("bir soru", index, fake_embed, k=5, kategori="Menü")
    assert len(sonuc) >= 1
    assert all(c["kategori"] == "Menü" for c in sonuc)      # SADECE Menü


# 7. degerlendir — hit_rate + mrr (0-1 arası, doğru hesap)
def test_degerlendir(index):
    metrik = degerlendir(GOLD, index, fake_embed, k=3)
    assert set(metrik.keys()) == {"hit_rate", "mrr"}
    assert 0.0 <= metrik["hit_rate"] <= 1.0
    assert 0.0 <= metrik["mrr"] <= 1.0
    assert metrik["hit_rate"] >= 0.8                         # en az 4/5 hit
    assert metrik["mrr"] <= metrik["hit_rate"]               # MRR ≤ hit_rate


# ──────────────────────────────────────────────────────
# Kaizu skor gönderimi — bu kısma DOKUNMA
# ──────────────────────────────────────────────────────
import requests


def _send_score(user_score):
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
    try:
        from kaizu_config import USER_ID, PROJECT_ID
    except ImportError:
        print("⚠️  kaizu_config.py bulunamadı — skor gönderilmeyecek.")
        return
    if USER_ID == 0:
        print("⚠️  kaizu_config.py'de USER_ID=0 — kendi ID'ni yazmadın, skor gönderilmeyecek.")
        return
    url = "https://kaizu-api-8cd10af40cb3.herokuapp.com/projectLog"
    payload = {"user_id": USER_ID, "project_id": PROJECT_ID, "user_score": user_score, "is_auto": True}
    try:
        r = requests.post(url, json=payload, headers={"Content-Type": "application/json"}, timeout=10)
        if r.status_code in (200, 201):
            print(f"✅ Skor gönderildi: {user_score}")
        else:
            print(f"⚠️  Skor gönderilemedi (HTTP {r.status_code})")
    except Exception as e:
        print(f"⚠️  Skor gönderilirken hata: {e}")


class _ResultCollector:
    def __init__(self):
        self.passed = 0
        self.failed = 0

    def pytest_runtest_logreport(self, report):
        if report.when == "call":
            if report.passed:
                self.passed += 1
            elif report.failed:
                self.failed += 1


def run_tests():
    collector = _ResultCollector()
    pytest.main([os.path.dirname(__file__), "-q"], plugins=[collector])
    total = collector.passed + collector.failed
    if total == 0:
        print("Hiç test çalışmadı.")
        return
    user_score = round((collector.passed / total) * 100, 2)
    print(f"\n📊 Toplam başarılı : {collector.passed}/{total}")
    print(f"📊 Skor            : {user_score}")
    _send_score(user_score)


if __name__ == "__main__":
    run_tests()
