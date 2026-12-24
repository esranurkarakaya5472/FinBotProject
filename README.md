# FinBot Pro

PDF ve Excel finansal raporlarla ilgili soruları, belgenin içeriğine dayanarak yanıtlayan RAG asistanı. CNR AI HUB'daki AI Agent Developer stajımda (Ocak – Mart 2026) geliştirdim.

## Nasıl çalışır

```
Belge → Parçalama → Embedding → ChromaDB
                                    │
Soru  → Benzerlik araması ──────────┘ → Gemini → Yanıt
```

| Dosya | Görev |
|---|---|
| `app.py` | Streamlit arayüzü, belge yükleme ve sohbet geçmişi |
| `embedding.py` | Belgeyi okuma, 1.000 karakterlik (200 örtüşmeli) parçalara bölme, vektörleştirme |
| `retriever.py` | Soruya en yakın parçaları ChromaDB'den getirme |
| `llm_client.py` | Bağlam ve soruyla Gemini'den yanıt üretme |

## Kurulum

```bash
git clone https://github.com/esranurkarakaya5472/FinBotProject.git
cd FinBotProject
pip install -r requirements.txt
export GOOGLE_API_KEY="anahtarınız"   # Windows: set GOOGLE_API_KEY=anahtarınız
streamlit run app.py
```

Anahtar, ortam değişkeni yerine Streamlit Secrets üzerinden de verilebilir. Denemek için depodaki örnek raporu (`TechNova_Finansal_Rapor_2025Q4.pdf`) yükleyebilirsiniz; rapordaki şirket ve rakamlar kurgudur.

## Güvenlik ve sınırlar

- API anahtarı kodda tutulmaz. Yüklenen dosya işlendikten sonra diskten silinir.
- Belge metni, embedding ve yanıt için Google Gemini API'sine gönderilir. Gizli belgelerle kullanmayın.
- Model, yanıtı yalnızca belgeye dayandırması için yönlendirilir; yine de rakamları kaynaktan doğrulayın.

## Teknolojiler

Python · LangChain · Google Gemini · ChromaDB · Streamlit · Pandas
