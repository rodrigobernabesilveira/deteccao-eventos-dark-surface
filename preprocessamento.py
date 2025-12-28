import re
import nltk
from bs4 import BeautifulSoup
from nltk.corpus import stopwords
from nltk.stem import RSLPStemmer
from unidecode import unidecode

# Carrega stopwords
nltk.download('stopwords')
nltk.download('rslp')
stop_words = set(stopwords.words('english'))
stop_words_spanish = set(stopwords.words('spanish'))
stop_words.update(["En"])


def preprocess_text(text):
    # Substituir caracteres com acentos por seus equivalentes sem acentos
    text = unidecode(text)
    # Converter o texto para minúsculo
    text = text.lower()
    # Substituir \\n por um espaço em branco
    text = re.sub(r'\s*\\n\s*', ' ', text)
    # Remover tags HTML
    text = BeautifulSoup(text, 'html.parser').get_text()
    # Remover links .onion
    text = re.sub(r'\S*\.onion\S*', ' ', text)
    # Remover URLs
    text = re.sub(r'http\S+', ' ', text)
    # Remover os title que aparecem em answers
    text = re.sub(r"'title': [^,]*,", ' ', text)
    # Remover os nomes de usuário que aparece em answers
    text = re.sub(r"'name': [^,]*,", ' ', text)
    # Remover os type que aparecem em answers
    text = re.sub(r"'type': [^,]*,", ' ', text)
    # Remover os author que aparecem em answers
    text = re.sub(r"'author': [^,]*,", ' ', text)
    # Remover sequência de kkkk
    text = re.sub(r'k{2,}\S*', ' ', text)

    # Remover termos com mais de 4 consoantes seguidas
    consoantes_5m = "([bcdfghjklmnpqrstvwxyz]{5,})"
    text = re.sub(consoantes_5m, " ", text)
    # Remover termos com mais de 5 vogais seguidas
    vogais_6m = "([aeiou]{6,})"
    text = re.sub(vogais_6m, " ", text)

    # Remover o texto links encontrados
    text = re.sub(r"links encontrados", ' ', text)
    text = re.sub(r"To view the content, you need to Sign In or Register.", ' ', text)

    # Substituir caracteres que não são letras por espaços em branco
    text = re.sub('[^A-Za-z]+', ' ', text)
    # Remover espaços em branco extras e substituir sequências de espaços em branco por um único espaço em branco
    text = re.sub('\s+', ' ', text.strip())
    # Remover stop words
    words = text.split()
    words = [word for word in words if word not in stop_words]
    words = [word for word in words if word not in stop_words_spanish]
    words = [word for word in words if len(word) > 2]
    text = ' '.join(words)
    return text