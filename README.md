# Name Generator Streamlit App

Streamlit-приложение для генерации имен на основе обученной языковой модели.

## Запуск локально

```bash
pip install -r requirements.txt
streamlit run app.py --server.port 8501
```

## Docker

```bash
docker build -t namegen-streamlit .
docker run --rm -p 8501:8501 namegen-streamlit
```
