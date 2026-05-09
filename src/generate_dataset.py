"""
Türkçe Kurumsal Bilgi Sistemi - Sentetik Veri Seti Üretici

Bu script, dönem projesi için kullanılacak kurumsal dokümanları ve
bunlara karşılık gelen test sorularını (ground-truth ile birlikte) üretir.

Dokümanlar gerçekçi kurumsal içerikler simüle eder:
- İnsan Kaynakları yönetmelikleri
- Bilgi güvenliği politikaları
- İş süreçleri prosedürleri
- Teknik standartlar
- İdari genelgeler
"""

import json
import os
import random
from pathlib import Path

# Proje kök dizini
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DOCUMENTS_DIR = DATA_DIR / "documents"

TARGET_CATEGORY_COUNTS = {
    "insan_kaynaklari": 16,
    "bilgi_guvenligi": 12,
    "is_surecleri": 12,
    "teknik_standartlar": 16,
    "idari_genelgeler": 12,
    "hukuki": 12,
}

CATEGORY_SOURCE_PREFIX = {
    "insan_kaynaklari": "IK",
    "bilgi_guvenligi": "BG",
    "is_surecleri": "IS",
    "teknik_standartlar": "TS",
    "idari_genelgeler": "IG",
    "hukuki": "HK",
}

ADDITIONAL_TOPICS = {
    "insan_kaynaklari": [
        "Disiplin Yonetmeligi",
        "Egitim ve Gelisim Politikasi",
        "Seyahat ve Konaklama Masraflari Proseduru",
        "Fazla Mesai Yonetimi",
        "Yan Haklar Politikasi",
        "Yetenek Yonetimi Proseduru",
        "Calisan Memnuniyeti Olcum Sureci",
        "Izin Devir ve Kapanis Sureci",
        "Vardiya Duzenleme Standartlari",
        "Isten Ayrilis Sureci Yonetimi",
        "Terfi Degerlendirme Kriterleri",
        "Mentorluk Programi Uygulama Esaslari",
    ],
    "bilgi_guvenligi": [
        "KVKK Uyum Sureci",
        "Olay Mudahale Plani",
        "Tedarikci Guvenligi Degerlendirme Sureci",
        "Mobil Cihaz Guvenlik Politikasi",
        "Kimlik ve Erisim Yonetimi",
        "Veri Siniflandirma Uygulama Rehberi",
        "Bulut Guvenligi Kontrol Proseduru",
        "Log Yonetimi ve Izlenebilirlik Politikasi",
        "Tehdit Istihbarati Degerlendirme Sureci",
    ],
    "is_surecleri": [
        "Butce Yonetim Sureci",
        "Degisiklik Yonetimi Proseduru",
        "Risk Yonetimi Cercevesi",
        "Ic Denetim Planlama Sureci",
        "Talep Yonetimi Sureci",
        "Hizmet Seviyesi Yonetimi",
        "Surec Performans Izleme Metodolojisi",
        "Tedarik Surekliligi Yonetimi",
        "Operasyonel Eskalasyon Proseduru",
    ],
    "teknik_standartlar": [
        "API Tasarim Standartlari",
        "CI-CD Politikasi",
        "Kod Inceleme Standardi",
        "Dokumantasyon Yasam Dongusu Standardi",
        "Test Otomasyon Standardi",
        "Gozlemlenebilirlik Standartlari",
        "Konteyner Guvenligi Standardi",
        "Dagitik Sistem Dayaniklilik Kriterleri",
        "Surum Yayinlama Standardi",
        "Performans Test Standardi",
        "Yapilandirma Yonetimi Standardi",
        "Mikroservis Sozlesme Yonetimi",
        "Olay Sonrasi Analiz Standardi",
    ],
    "idari_genelgeler": [
        "Arac Kiralama ve Kullanim Esaslari",
        "Temsil ve Agirlama Harcamalari Genelgesi",
        "Toplanti Yonetimi Genelgesi",
        "Imza Yetkileri ve Devir Esaslari",
        "Arsiv ve Evrak Yonetimi Genelgesi",
        "Ofis Kullanim ve Ortak Alan Kurallari",
        "Ziyaretci Kabul Sureci",
        "Kurumsal Etkinlik Duzenleme Esaslari",
        "Fiziksel Guvenlik Uygulama Talimati",
        "Resmi Yazisma Duzeni Genelgesi",
    ],
    "hukuki": [
        "Sozlesme Yonetimi Proseduru",
        "Fikri Mulkiyet Koruma Politikasi",
        "Gizlilik Sozlesmeleri Uygulama Rehberi",
        "Kisisel Veri Isleme Envanter Sureci",
        "Ticari Sirlarin Korunmasi Politikasi",
        "Uyusmazlik Yonetimi ve Arabuluculuk Sureci",
        "Rekabet Hukuku Uyum Politikasi",
        "Telif Haklari Kullanim Proseduru",
        "Yasal Uyum Izleme Sureci",
        "Sozlesme Risk Degerlendirme Standardi",
        "Ucuncu Taraf Hukuki Inceleme Sureci",
        "Dava ve Icra Takip Yonetimi",
    ],
}


def _build_synthetic_document(category: str, topic: str, seq: int) -> dict:
    approval_hours = 4 + (seq % 4) * 2
    review_cycle_days = 30 + (seq % 5) * 15
    retention_months = 12 + (seq % 5) * 6
    training_hours = 6 + (seq % 4) * 2

    return {
        "title": topic,
        "category": category,
        "source": f"{CATEGORY_SOURCE_PREFIX[category]}-PRO-{seq:03d}",
        "content": f"""Madde 1 - Amac
Bu dokuman {topic} kapsaminda uygulanacak surec ve sorumluluklari tanimlar.

Madde 2 - Onay ve Uygulama
{topic} kapsamindaki talepler en gec {approval_hours} saat icinde onaylanir. Uygulama kayitlari merkezi surec yonetim sisteminde tutulur.

Madde 3 - Gozden Gecirme
Surec performansi {review_cycle_days} gunde bir gozden gecirilir. Gerekli guncellemeler ilgili birim yoneticisi tarafindan yururluge alinir.

Madde 4 - Saklama ve Uyum
{topic} kapsaminda uretilen kayitlar en az {retention_months} ay saklanir. Uyum bulgulari ceyrek donem raporlarinda ust yonetime sunulur.

Madde 5 - Egitim ve Iletisim
Surecte gorevli personele yilda en az {training_hours} saat egitim verilir. Guncel prosedur degisiklikleri duyuru kanallari uzerinden paylasilir.""",
        "qa_pairs": [
            {
                "question": f"{topic} kapsaminda onay suresi kac saattir?",
                "answer": f"{topic} kapsamindaki talepler en gec {approval_hours} saat icinde onaylanir.",
            },
            {
                "question": f"{topic} kayitlari kac ay saklanir ve surec kac gunde bir gozden gecirilir?",
                "answer": f"{topic} kapsaminda uretilen kayitlar en az {retention_months} ay saklanir ve surec performansi {review_cycle_days} gunde bir gozden gecirilir.",
            },
        ],
    }


def _expand_documents(all_docs: list) -> list:
    docs_by_category = {}
    for doc in all_docs:
        docs_by_category.setdefault(doc["category"], []).append(doc)

    for category, target_count in TARGET_CATEGORY_COUNTS.items():
        current_docs = docs_by_category.get(category, [])
        current_count = len(current_docs)
        if current_count >= target_count:
            continue

        topics = ADDITIONAL_TOPICS.get(category, [])
        for idx in range(target_count - current_count):
            seq = current_count + idx + 1
            topic = topics[idx] if idx < len(topics) else f"{category.replace('_', ' ').title()} Politikasi {seq}"
            new_doc = _build_synthetic_document(category, topic, seq)
            current_docs.append(new_doc)
            all_docs.append(new_doc)

        docs_by_category[category] = current_docs

    return all_docs


def _fallback_qa_pairs(doc: dict) -> list:
    content = doc.get("content", "")
    sentences = [s.strip() for s in content.replace("\n", " ").split(".") if len(s.strip()) > 20]

    first_sentence = sentences[0] + "." if sentences else f"{doc['title']} dokumani surec kurallarini tanimlar."
    second_sentence = sentences[1] + "." if len(sentences) > 1 else first_sentence

    return [
        {
            "question": f"{doc['title']} dokumaninin kapsami nedir?",
            "answer": first_sentence,
        },
        {
            "question": f"{doc['title']} icin belirtilen temel gerekliliklerden biri nedir?",
            "answer": second_sentence,
        },
    ]


def generate_documents():
    """Kurumsal dokümanları üretir."""

    documents = []

    # =============================================
    # KATEGORİ 1: İNSAN KAYNAKLARI YÖNETMELİKLERİ
    # =============================================

    ik_docs = [
        {
            "title": "Yıllık İzin Kullanım Yönetmeliği",
            "category": "insan_kaynaklari",
            "source": "IK-YON-001",
            "content": """Madde 1 - Amaç ve Kapsam
Bu yönetmelik, şirket bünyesinde çalışan tüm personelin yıllık ücretli izin haklarının kullanımına ilişkin usul ve esasları düzenler. 4857 sayılı İş Kanunu'nun 53-60. maddeleri çerçevesinde hazırlanmıştır.

Madde 2 - İzin Süreleri
Hizmet süresi bir yıldan beş yıla kadar olan çalışanlara yılda on dört gün izin verilir. Beş yıldan fazla on beş yıldan az hizmet süresi olan çalışanlara yılda yirmi gün izin verilir. On beş yıl ve daha fazla hizmet süresi olan çalışanlara yılda yirmi altı gün izin verilir. Yer altı işlerinde çalışanlar için bu süreler dört gün artırılarak uygulanır.

Madde 3 - İzin Kullanım Esasları
Yıllık izin hakkı devredilmez ve bir sonraki takvim yılına aktarılamaz. İzin kullanım talebinin en az on beş gün önceden yazılı olarak ilgili birim yöneticisine bildirilmesi zorunludur. Birim yöneticisi, iş yoğunluğunu değerlendirerek izin talebini onaylar veya erteleyebilir. Erteleme süresi altmış günü geçemez.

Madde 4 - Mazeret İzinleri
Evlenme halinde beş gün, birinci derece yakınların vefatında üç gün, eşin doğum yapması halinde beş gün mazeret izni verilir. Mazeret izinleri yıllık izinden düşülmez ve ücretli olarak kullandırılır.

Madde 5 - İzin Onay Süreci
Çalışan izin talebini İnsan Kaynakları Bilgi Sistemi üzerinden oluşturur. Talep sırasıyla birim yöneticisi, departman müdürü ve İK departmanı tarafından değerlendirilir. Onay süreci en geç beş iş günü içinde tamamlanır."""
        },
        {
            "title": "Performans Değerlendirme Sistemi Prosedürü",
            "category": "insan_kaynaklari",
            "source": "IK-PRO-002",
            "content": """Madde 1 - Amaç
Bu prosedür, çalışan performansının objektif kriterlere göre değerlendirilmesi, gelişim alanlarının belirlenmesi ve kariyer planlamasının yapılması amacıyla oluşturulmuştur.

Madde 2 - Değerlendirme Dönemleri
Performans değerlendirmesi yılda iki kez gerçekleştirilir. İlk değerlendirme Haziran ayının son haftasında, ikinci değerlendirme Aralık ayının son haftasında yapılır. Her değerlendirme dönemi öncesinde çalışanlara en az iki hafta önceden bildirim yapılır.

Madde 3 - Değerlendirme Kriterleri
Teknik yetkinlik yüzde otuz, iş hedeflerine ulaşma yüzde yirmi beş, takım çalışması yüzde yirmi, iletişim becerileri yüzde on beş ve liderlik potansiyeli yüzde on ağırlığa sahiptir. Her kriter bir ile beş arasında puanlanır. Genel performans puanı ağırlıklı ortalama ile hesaplanır.

Madde 4 - Hedef Belirleme
Her değerlendirme döneminin başında çalışan ve yöneticisi birlikte SMART kriterlere uygun hedefler belirler. Hedefler spesifik, ölçülebilir, ulaşılabilir, ilgili ve zamanlı olmalıdır. Dönem içinde hedeflerde değişiklik gerektiğinde İK departmanının onayı alınır.

Madde 5 - Geri Bildirim Süreci
Değerlendirme sonuçları yüz yüze görüşme ile çalışana iletilir. Çalışan değerlendirme sonucuna beş iş günü içinde itiraz edebilir. İtirazlar İK Komisyonu tarafından on iş günü içinde karara bağlanır."""
        },
        {
            "title": "İşe Alım ve Oryantasyon Prosedürü",
            "category": "insan_kaynaklari",
            "source": "IK-PRO-003",
            "content": """Madde 1 - Amaç
Bu prosedür, şirketin personel ihtiyacının belirlenmesinden işe alım sürecinin tamamlanmasına ve yeni çalışanın oryantasyonuna kadar olan tüm aşamaları düzenler.

Madde 2 - Personel Talebi
Birim yöneticisi personel ihtiyacını İK Talep Formu ile bildirir. Formda pozisyonun gereklilikleri, aranan nitelikler ve bütçe onayı yer alır. Talep üst yönetim onayından geçtikten sonra İK departmanı süreci başlatır.

Madde 3 - Aday Değerlendirme
Adaylar üç aşamalı bir süreçten geçer. Birinci aşamada özgeçmiş taraması yapılır. İkinci aşamada teknik mülakat gerçekleştirilir. Üçüncü aşamada yetkinlik bazlı mülakat ve referans kontrolü yapılır. Teknik mülakatlar ilgili birim yöneticisi tarafından yürütülür.

Madde 4 - Oryantasyon Programı
Yeni çalışanlar için iki haftalık oryantasyon programı uygulanır. İlk hafta genel şirket tanıtımı, İK süreçleri ve bilgi güvenliği eğitimlerini kapsar. İkinci hafta birime özgü iş süreçleri eğitimi ve mentor eşleştirmesi yapılır. Oryantasyon sonunda değerlendirme sınavı uygulanır.

Madde 5 - Deneme Süresi
Deneme süresi iki ay olarak belirlenmiştir. Bu süre içinde çalışanın performansı haftalık olarak değerlendirilir. Deneme süresi sonunda başarılı bulunan çalışanların kadro ataması yapılır."""
        },
        {
            "title": "Uzaktan Çalışma Politikası",
            "category": "insan_kaynaklari",
            "source": "IK-POL-004",
            "content": """Madde 1 - Amaç ve Kapsam
Bu politika, şirket çalışanlarının uzaktan çalışma koşullarını, hak ve sorumluluklarını düzenler. Hibrit çalışma modeli kapsamında haftada en fazla üç gün uzaktan çalışma yapılabilir.

Madde 2 - Uygunluk Kriterleri
Uzaktan çalışma hakkından yararlanabilmek için çalışanın en az altı aylık kıdeme sahip olması, son performans değerlendirmesinde en az üç puan almış olması ve görev tanımının uzaktan çalışmaya uygun olması gerekir. Üretim, güvenlik ve saha operasyonları pozisyonları uzaktan çalışma kapsamı dışındadır.

Madde 3 - Teknik Gereksinimler
Çalışan en az yirmi beş megabit bant genişliğine sahip internet bağlantısı sağlamakla yükümlüdür. Şirket tarafından sağlanan VPN bağlantısı zorunlu olarak kullanılmalıdır. İş bilgisayarının şirket dışına çıkarılması için İT departmanından izin alınması gerekir.

Madde 4 - Çalışma Saatleri ve Erişilebilirlik
Uzaktan çalışma günlerinde mesai saatleri dokuz ile on sekiz arasındadır. Çalışan bu saatler içinde anlık mesajlaşma ve e-posta yoluyla erişilebilir durumda olmalıdır. Günlük en az bir adet ekip toplantısına katılım zorunludur.

Madde 5 - Bilgi Güvenliği
Uzaktan çalışma sırasında şirket verilerine yalnızca şifreli bağlantı üzerinden erişilmelidir. Ekran paylaşımı yapılan toplantılarda gizli bilgilerin görünmemesine dikkat edilmelidir. Kişisel cihazlar üzerinde şirket verisi saklanması yasaktır."""
        },
    ]

    # =============================================
    # KATEGORİ 2: BİLGİ GÜVENLİĞİ POLİTİKALARI
    # =============================================

    bg_docs = [
        {
            "title": "Bilgi Güvenliği Yönetim Sistemi Politikası",
            "category": "bilgi_guvenligi",
            "source": "BG-POL-001",
            "content": """Madde 1 - Amaç
Bu politika, şirketin bilgi varlıklarının gizlilik, bütünlük ve erişilebilirlik ilkeleri doğrultusunda korunmasını sağlamak amacıyla hazırlanmıştır. ISO 27001:2022 standardı referans alınmıştır.

Madde 2 - Bilgi Sınıflandırması
Şirket bilgileri dört seviyede sınıflandırılır. Çok gizli seviye yönetim kurulu kararları, finansal veriler ve stratejik planları kapsar. Gizli seviye müşteri bilgileri, sözleşmeler ve teknik dokümantasyonu kapsar. Kurum içi seviye iç yazışmalar ve prosedürleri kapsar. Genel seviye kamuya açık bilgileri kapsar.

Madde 3 - Erişim Kontrolü
Bilgi varlıklarına erişim en az yetki ilkesine göre düzenlenir. Her kullanıcıya yalnızca görevini yerine getirmesi için gerekli minimum erişim hakları verilir. Erişim hakları üç ayda bir gözden geçirilir. Ayrılan personelin erişim hakları aynı gün içinde iptal edilir.

Madde 4 - Parola Politikası
Parolalar en az on iki karakter uzunluğunda olmalıdır. Büyük harf, küçük harf, rakam ve özel karakter içermelidir. Parolalar doksan günde bir değiştirilmelidir. Son beş parola tekrar kullanılamaz. Üç başarısız giriş denemesinden sonra hesap otuz dakika süreyle kilitlenir.

Madde 5 - Olay Müdahale
Bilgi güvenliği olayları derhal Bilgi Güvenliği Ekibine raporlanmalıdır. Ekip olayı dört saat içinde sınıflandırır ve müdahale planını devreye alır. Kritik olaylarda yönetim kuruluna bilgilendirme yapılır. Tüm olaylar olay yönetim sisteminde kayıt altına alınır."""
        },
        {
            "title": "Ağ Güvenliği Prosedürü",
            "category": "bilgi_guvenligi",
            "source": "BG-PRO-002",
            "content": """Madde 1 - Amaç
Bu prosedür, kurumsal ağ altyapısının güvenliğini sağlamak için uygulanacak kontrolleri ve süreçleri tanımlar.

Madde 2 - Ağ Segmentasyonu
Kurumsal ağ üç ana segmente ayrılmıştır. Üretim ağı kritik iş uygulamalarını barındırır. Ofis ağı çalışan bilgisayarlarını kapsar. DMZ bölgesi dışarıya açık servisleri içerir. Segmentler arası trafik güvenlik duvarı kuralları ile kontrol edilir.

Madde 3 - Güvenlik Duvarı Kuralları
Varsayılan kural olarak tüm trafik engellenir. Yalnızca onaylanmış servisler için spesifik kurallar tanımlanır. Kural değişiklikleri değişiklik yönetimi sürecine tabidir ve en az iki yetkili onayı gerektirir. Kurallar aylık olarak gözden geçirilir.

Madde 4 - Sızma Testi
Yılda iki kez harici firma tarafından sızma testi gerçekleştirilir. Test sonuçları risk seviyelerine göre sınıflandırılır. Kritik ve yüksek seviyeli bulgular otuz gün içinde giderilmelidir. Orta seviye bulgular altmış gün içinde giderilmelidir.

Madde 5 - VPN Kullanımı
Kurumsal ağa uzaktan erişim yalnızca VPN üzerinden yapılabilir. VPN bağlantısı için çok faktörlü kimlik doğrulama zorunludur. VPN oturumları sekiz saat sonra otomatik olarak sonlandırılır. Eşzamanlı VPN bağlantısı kullanıcı başına bir ile sınırlıdır."""
        },
        {
            "title": "Veri Yedekleme ve Kurtarma Prosedürü",
            "category": "bilgi_guvenligi",
            "source": "BG-PRO-003",
            "content": """Madde 1 - Amaç
Bu prosedür, kurumsal verilerin düzenli olarak yedeklenmesi ve olası felaket senaryolarında kurtarılması süreçlerini tanımlar. İş sürekliliği planının kritik bir bileşenidir.

Madde 2 - Yedekleme Stratejisi
Üç katmanlı yedekleme stratejisi uygulanır. Günlük artımlı yedekleme her gece saat iki ile dört arasında gerçekleştirilir. Haftalık tam yedekleme Pazar günleri saat bir ile beş arasında alınır. Aylık arşiv yedeklemesi her ayın ilk Pazar günü yapılır ve bir yıl süreyle saklanır.

Madde 3 - Yedek Depolama
Yedekler şifreli olarak üç farklı lokasyonda saklanır. Birincil kopya ana veri merkezinde tutulur. İkincil kopya felaket kurtarma merkezinde bulunur. Üçüncül kopya bulut ortamında şifreli olarak depolanır. Yedekler AES-256 şifreleme algoritması ile korunur.

Madde 4 - Kurtarma Hedefleri
Kurtarma Noktası Hedefi dört saat olarak belirlenmiştir. Bu, en fazla dört saatlik veri kaybının kabul edilebilir olduğu anlamına gelir. Kurtarma Süresi Hedefi sekiz saat olarak belirlenmiştir. Kritik sistemlerin sekiz saat içinde devreye alınması hedeflenir.

Madde 5 - Test ve Doğrulama
Yedek kurtarma testleri üç ayda bir gerçekleştirilir. Test sonuçları dokümante edilir ve yönetime raporlanır. Başarısız testler kök neden analizi ile incelenir ve düzeltici aksiyonlar uygulanır."""
        },
    ]

    # =============================================
    # KATEGORİ 3: İŞ SÜREÇLERİ PROSEDÜRLERİ
    # =============================================

    is_docs = [
        {
            "title": "Satın Alma Süreç Prosedürü",
            "category": "is_surecleri",
            "source": "IS-PRO-001",
            "content": """Madde 1 - Amaç
Bu prosedür, şirketin mal ve hizmet satın alma süreçlerinin standartlaştırılması, şeffaflığın sağlanması ve maliyet etkinliğinin artırılması amacıyla hazırlanmıştır.

Madde 2 - Satın Alma Limitleri
On bin Türk Lirasına kadar olan alımlar birim yöneticisi onayı ile gerçekleştirilir. On bin ile yüz bin Türk Lirası arasındaki alımlar direktör onayı gerektirir. Yüz bin Türk Lirasını aşan alımlar genel müdür onayına tabidir. Beş yüz bin Türk Lirasını aşan alımlar yönetim kurulu kararı gerektirir.

Madde 3 - Tedarikçi Seçimi
Yüz bin Türk Lirasını aşan alımlarda en az üç tedarikçiden teklif alınması zorunludur. Teklifler fiyat, kalite, teslimat süresi ve referanslar bazında değerlendirilir. Değerlendirme puanlama matrisi kullanılarak yapılır. En yüksek puanı alan tedarikçi ile sözleşme imzalanır.

Madde 4 - Sipariş ve Teslimat
Onaylanan satın alma talepleri Satın Alma Sipariş Formu ile tedarikçiye iletilir. Teslimat sırasında malzeme kontrol formu doldurulur. Uygunsuzluk tespit edilmesi halinde malzeme reddedilir ve tedarikçiye bildirim yapılır. Kabul edilen malzemeler depo girişi yapılarak envanter sistemine kaydedilir.

Madde 5 - Ödeme Süreci
Fatura, teslimat belgesi ve sipariş formu karşılaştırılarak üçlü eşleştirme yapılır. Eşleştirme başarılı ise ödeme emri oluşturulur. Standart ödeme vadesi otuz gündür. Erken ödeme iskontosu uygulanması halinde finans müdürü onayı gerekir."""
        },
        {
            "title": "Kalite Kontrol ve Süreç İyileştirme Prosedürü",
            "category": "is_surecleri",
            "source": "IS-PRO-002",
            "content": """Madde 1 - Amaç
Bu prosedür, üretim ve hizmet süreçlerinde kalite standartlarının sağlanması ve sürekli iyileştirme kültürünün oluşturulması amacıyla hazırlanmıştır. ISO 9001:2015 standardı referans alınmıştır.

Madde 2 - Kalite Kontrol Noktaları
Her süreçte en az üç kritik kontrol noktası tanımlanmıştır. Giriş kontrolü ham madde ve malzemelerin spesifikasyonlara uygunluğunu denetler. Proses kontrolü üretim aşamalarında ara kontroller yapar. Çıkış kontrolü nihai ürünün müşteri gereksinimlerini karşıladığını doğrular.

Madde 3 - Uygunsuzluk Yönetimi
Tespit edilen uygunsuzluklar üç seviyede sınıflandırılır. Kritik uygunsuzluklar ürünün kullanım güvenliğini etkiler ve derhal üretim durdurulur. Büyük uygunsuzluklar ürün işlevselliğini etkiler ve düzeltici faaliyet başlatılır. Küçük uygunsuzluklar kozmetik niteliktedir ve kayıt altına alınır.

Madde 4 - Sürekli İyileştirme
PDCA döngüsü tüm süreçlerde uygulanır. Planla aşamasında iyileştirme fırsatları belirlenir. Uygula aşamasında pilot uygulama yapılır. Kontrol et aşamasında sonuçlar ölçülür. Önlem al aşamasında başarılı uygulamalar standartlaştırılır. Her departman yılda en az dört iyileştirme projesi yürütür.

Madde 5 - İç Denetim
İç kalite denetimleri yılda iki kez gerçekleştirilir. Denetim ekibi farklı departmanlardan yetkili denetçilerden oluşur. Denetim bulguları yönetim gözden geçirme toplantısında değerlendirilir. Düzeltici faaliyetlerin etkinliği takip denetimleri ile doğrulanır."""
        },
        {
            "title": "Proje Yönetimi Çerçeve Prosedürü",
            "category": "is_surecleri",
            "source": "IS-PRO-003",
            "content": """Madde 1 - Amaç
Bu prosedür, şirket bünyesinde yürütülen tüm projelerin standart bir çerçevede yönetilmesini sağlar. PMBOK kılavuzu ve Çevik metodolojiler referans alınmıştır.

Madde 2 - Proje Başlatma
Proje önerisi iş gerekçesi dokümanı ile sunulur. Doküman projenin beklenen faydalarını, maliyetini, süresini ve risklerini içerir. Proje Değerlendirme Komitesi öneriyi yirmi iş günü içinde karara bağlar. Onaylanan projeler için proje yöneticisi atanır.

Madde 3 - Proje Planlama
Proje yöneticisi otuz gün içinde proje planını hazırlar. Plan iş kırılım yapısı, zaman çizelgesi, kaynak planı, risk planı ve iletişim planını içerir. Plan proje sponsoru tarafından onaylanır. Onay sonrası proje kaynak tahsisi yapılır.

Madde 4 - Proje İzleme
Haftalık ilerleme raporları proje yöneticisi tarafından hazırlanır. Aylık durum toplantıları proje sponsoru katılımıyla gerçekleştirilir. Proje bütçesinde yüzde on sapma uyarı eşiğidir. Yüzde yirmi sapma proje değerlendirme toplantısı tetikler.

Madde 5 - Proje Kapatma
Proje çıktıları kabul testlerinden geçirilir. Müşteri veya iç paydaş kabul onayı alınır. Proje kapanış raporu hazırlanır. Alınan dersler dokümante edilir ve bilgi tabanına eklenir. Proje ekibi performans değerlendirmesi yapılır."""
        },
    ]

    # =============================================
    # KATEGORİ 4: TEKNİK STANDARTLAR
    # =============================================

    teknik_docs = [
        {
            "title": "Yazılım Geliştirme Yaşam Döngüsü Standardı",
            "category": "teknik_standartlar",
            "source": "TS-STD-001",
            "content": """Madde 1 - Amaç
Bu standart, yazılım geliştirme projelerinde izlenecek yaşam döngüsü süreçlerini tanımlar. Tüm yazılım projeleri bu standarda uygun olarak yürütülür.

Madde 2 - Geliştirme Metodolojisi
Üç aydan kısa projeler için Scrum metodolojisi uygulanır. Sprint süresi iki hafta olarak belirlenmiştir. Üç aydan uzun projeler için SAFe çerçevesi kullanılır. Program artışları on haftalık döngülerle planlanır. Tüm projelerde sürekli entegrasyon ve sürekli dağıtım uygulanır.

Madde 3 - Kod Kalitesi
Kod incelemesi her birleştirme isteği için zorunludur. En az bir kıdemli geliştirici onayı gerekir. Birim test kapsama oranı en az yüzde seksen olmalıdır. Statik kod analizi SonarQube ile yapılır. Kritik ve yüksek seviyeli kod kokuları birleştirme öncesinde giderilmelidir.

Madde 4 - Sürüm Yönetimi
Anlamsal sürümleme kullanılır. Ana sürüm geriye uyumsuz değişikliklerde artırılır. Alt sürüm geriye uyumlu yeni özellikler eklenmesinde artırılır. Yama sürümü hata düzeltmelerinde artırılır. Her sürüm için değişiklik günlüğü tutulur.

Madde 5 - Dokümantasyon
API dokümantasyonu OpenAPI spesifikasyonunda hazırlanır. Mimari kararlar ADR formatında kayıt altına alınır. Kullanıcı kılavuzları her sürüm ile birlikte güncellenir. Teknik borç düzenli olarak takip edilir ve her çeyrek dönemde azaltma planı oluşturulur."""
        },
        {
            "title": "Veritabanı Yönetimi Standardı",
            "category": "teknik_standartlar",
            "source": "TS-STD-002",
            "content": """Madde 1 - Amaç
Bu standart, kurumsal veritabanı sistemlerinin tasarımı, yönetimi ve bakımına ilişkin kuralları belirler.

Madde 2 - Veritabanı Tasarımı
İlişkisel veritabanları en az üçüncü normal forma uygun tasarlanır. Tablo ve sütun isimlendirmesinde snake_case notasyonu kullanılır. Her tablo birincil anahtara sahip olmalıdır. Yabancı anahtar kısıtlamaları tanımlanmalıdır. İndeksler sorgu performans analizi sonucunda oluşturulur.

Madde 3 - Performans Yönetimi
Yavaş sorgu günlüğü etkinleştirilir. İki saniyeyi aşan sorgular analiz edilir. İndeks kullanım istatistikleri haftalık olarak gözden geçirilir. Veritabanı boyutu aylık olarak raporlanır. Tablo istatistikleri otomatik olarak günlük güncellenir.

Madde 4 - Güvenlik
Veritabanı kullanıcıları en az yetki ilkesine göre oluşturulur. Uygulama hesapları yalnızca DML işlemlerine yetkilidir. DDL işlemleri yalnızca veritabanı yöneticisi tarafından gerçekleştirilir. Tüm bağlantılar SSL/TLS şifrelemesi ile korunur.

Madde 5 - Bakım
Otomatik vakum işlemi günlük olarak çalıştırılır. İndeks yeniden oluşturma işlemi haftalık olarak yapılır. Veritabanı sağlık kontrolleri günlük olarak gerçekleştirilir. Disk kullanım oranı yüzde seksen eşiğini aştığında uyarı oluşturulur."""
        },
        {
            "title": "Sistem Mimarisi ve Altyapı Standardı",
            "category": "teknik_standartlar",
            "source": "TS-STD-003",
            "content": """Madde 1 - Amaç
Bu standart, kurumsal bilgi teknolojileri altyapısının tasarımı ve yönetimine ilişkin ilkeleri belirler.

Madde 2 - Mimari İlkeler
Mikro hizmet mimarisi tercih edilir. Her hizmet bağımsız olarak dağıtılabilir ve ölçeklenebilir olmalıdır. Hizmetler arası iletişim REST API veya mesaj kuyrukları üzerinden sağlanır. Tek hata noktası oluşturulmaması için yedekli mimari tasarlanır.

Madde 3 - Konteyner Yönetimi
Tüm uygulamalar Docker konteynerleri içinde çalıştırılır. Kubernetes orkestrasyon platformu olarak kullanılır. Her ortam için ayrı ad alanı tanımlanır. Kaynak limitleri her konteyner için belirtilir. CPU limiti iki çekirdek, bellek limiti dört gigabayt varsayılan değerlerdir.

Madde 4 - İzleme ve Günlükleme
Merkezi günlükleme için ELK yığını kullanılır. Metrik toplama için Prometheus ve görselleştirme için Grafana kullanılır. Her hizmet sağlık kontrol uç noktası sunar. Uyarı kuralları servis seviyesi hedeflerine göre tanımlanır. Yanıt süresi iki saniyeyi aşan istekler uyarı tetikler.

Madde 5 - Felaket Kurtarma
İki coğrafi bölgede aktif-pasif yapıda veri merkezi bulunur. Otomatik yük devretme mekanizması yapılandırılır. Yük devretme süresi en fazla beş dakikadır. Felaket kurtarma tatbikatı yılda iki kez gerçekleştirilir."""
        },
    ]

    # =============================================
    # KATEGORİ 5: İDARİ GENELGELER
    # =============================================

    idari_docs = [
        {
            "title": "İş Sağlığı ve Güvenliği Genelgesi",
            "category": "idari_genelgeler",
            "source": "IG-GEN-001",
            "content": """Madde 1 - Amaç
Bu genelge, 6331 sayılı İş Sağlığı ve Güvenliği Kanunu kapsamında çalışanların sağlık ve güvenliğinin korunmasına yönelik uyulması gereken kuralları düzenler.

Madde 2 - Risk Değerlendirmesi
İşyerinde risk değerlendirmesi yılda bir kez yapılır. Değişen koşullarda ek değerlendirme gerçekleştirilir. Risk değerlendirmesi beş adımda yürütülür: tehlikelerin belirlenmesi, risklerin değerlendirilmesi, kontrol önlemlerinin belirlenmesi, uygulanması ve izlenmesi.

Madde 3 - Eğitim Zorunlulukları
Tüm çalışanlar işe başlamadan önce temel İSG eğitimi alır. Tehlikeli sınıfta yer alan işlerde yılda on altı saat İSG eğitimi zorunludur. Az tehlikeli sınıfta sekiz saat eğitim verilir. Eğitimler İSG uzmanı tarafından verilir ve katılım belgelenir.

Madde 4 - Kişisel Koruyucu Donanım
İşveren gerekli kişisel koruyucu donanımları ücretsiz olarak sağlar. Çalışanlar verilen donanımları kullanmakla yükümlüdür. Donanımların bakım ve kontrolü üç ayda bir yapılır. Hasarlı donanımlar derhal değiştirilir.

Madde 5 - Acil Durum Planı
Yangın, deprem ve kimyasal sızıntı senaryoları için acil durum planları hazırlanmıştır. Tahliye tatbikatı altı ayda bir gerçekleştirilir. Her katta en az iki acil durum sorumlusu görevlendirilmiştir. İlk yardım malzemeleri aylık olarak kontrol edilir."""
        },
        {
            "title": "Kurumsal İletişim ve Sosyal Medya Politikası",
            "category": "idari_genelgeler",
            "source": "IG-GEN-002",
            "content": """Madde 1 - Amaç
Bu politika, şirketin iç ve dış iletişim kanallarının etkin kullanımını ve kurumsal itibarın korunmasını düzenler.

Madde 2 - İç İletişim
Resmi iç yazışmalar kurumsal e-posta sistemi üzerinden yapılır. Anlık mesajlaşma için şirket onaylı platform kullanılır. Departmanlar arası bilgilendirmeler haftalık bülten ile paylaşılır. Üst yönetim duyuruları intranet üzerinden yayınlanır.

Madde 3 - Dış İletişim
Basın açıklamaları yalnızca kurumsal iletişim departmanı tarafından yapılır. Çalışanlar medya kuruluşlarına şirket adına beyanda bulunamaz. Sektörel etkinliklerde sunum yapacak çalışanlar kurumsal iletişim onayı alır. Müşteri şikayetleri en geç kırk sekiz saat içinde yanıtlanır.

Madde 4 - Sosyal Medya Kuralları
Çalışanlar kişisel sosyal medya hesaplarında şirket gizli bilgilerini paylaşamaz. Şirket logosunun kişisel hesaplarda kullanımı yasaktır. Olumsuz yorumlara sosyal medya üzerinden yanıt verilmez. Kurumsal sosyal medya hesapları iletişim departmanı tarafından yönetilir.

Madde 5 - Kriz İletişimi
Kriz durumlarında iletişim yalnızca Kriz İletişim Ekibi tarafından yürütülür. İlk açıklama olaydan en geç dört saat sonra yapılır. Çalışanlara iç bilgilendirme dış açıklama öncesinde yapılır. Tüm kriz iletişim faaliyetleri kayıt altına alınır."""
        },
    ]

    # Tüm dokümanları birleştir
    all_docs = ik_docs + bg_docs + is_docs + teknik_docs + idari_docs
    all_docs = _expand_documents(all_docs)

    for i, doc in enumerate(all_docs):
        doc["id"] = i + 1
        documents.append(doc)

    return documents


def generate_test_queries():
    """Test sorularini ve ground-truth cevaplarini uretir."""
    target_query_count = 160
    documents = generate_documents()
    queries = []
    query_id = 1

    for doc in documents:
        qa_pairs = doc.get("qa_pairs", [])
        if not qa_pairs:
            qa_pairs = _fallback_qa_pairs(doc)

        for qa in qa_pairs[:2]:
            queries.append(
                {
                    "id": query_id,
                    "question": qa["question"],
                    "expected_answer": qa["answer"],
                    "category": doc["category"],
                    "relevant_doc_ids": [doc["id"]],
                }
            )
            query_id += 1

    if len(queries) > target_query_count:
        queries = queries[:target_query_count]
        for idx, q in enumerate(queries, start=1):
            q["id"] = idx
        return queries

    doc_index = 0
    while len(queries) < target_query_count:
        doc = documents[doc_index % len(documents)]
        queries.append(
            {
                "id": len(queries) + 1,
                "question": f"{doc['title']} dokumaninda belirtilen bir uyum gerekliligini aciklayin.",
                "expected_answer": _fallback_qa_pairs(doc)[0]["answer"],
                "category": doc["category"],
                "relevant_doc_ids": [doc["id"]],
            }
        )
        doc_index += 1

    return queries


def save_dataset():
    """Veri setini dosyalara kaydeder."""

    os.makedirs(DOCUMENTS_DIR, exist_ok=True)

    # Dokümanları kaydet
    documents = generate_documents()
    docs_path = DATA_DIR / "documents.json"
    with open(docs_path, "w", encoding="utf-8") as f:
        json.dump(documents, f, ensure_ascii=False, indent=2)

    # Her dokümanı ayrı dosya olarak da kaydet (RAG için)
    for doc in documents:
        doc_path = DOCUMENTS_DIR / f"doc_{doc['id']:03d}_{doc['source']}.txt"
        with open(doc_path, "w", encoding="utf-8") as f:
            f.write(f"Başlık: {doc['title']}\n")
            f.write(f"Kategori: {doc['category']}\n")
            f.write(f"Kaynak: {doc['source']}\n")
            f.write(f"---\n\n")
            f.write(doc['content'])

    # Test sorgularını kaydet
    queries = generate_test_queries()
    queries_path = DATA_DIR / "test_queries.json"
    with open(queries_path, "w", encoding="utf-8") as f:
        json.dump(queries, f, ensure_ascii=False, indent=2)

    print(f"Toplam {len(documents)} dokuman olusturuldu: {docs_path}")
    print(f"Toplam {len(queries)} test sorgusu olusturuldu: {queries_path}")
    print(f"Dokuman dosyalari: {DOCUMENTS_DIR}")

    return documents, queries


if __name__ == "__main__":
    save_dataset()
