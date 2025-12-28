from summa import keywords
from sklearn.cluster import KMeans
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import spacy
import en_core_web_md
from sentence_transformers import SentenceTransformer

full_text_col = 'full_text'
modelSBert = SentenceTransformer("all-MiniLM-L6-v2")

#usando gpu no spacy
spacy.require_gpu()
#nlp = spacy.blank("en")
nlp = en_core_web_md.load(exclude=["tagger", "parser", "senter", "attribute_ruler", "lemmatizer","ner"])

def aplica_tfidf(corpus):
    # 1. TRATAMENTO DE DOCUMENTOS VAZIOS
    # Cria uma lista de textos corrigidos.
    corpus_corrigido = []

    # Define um token seguro.
    placeholder_token = "placeholder_para_documentos_vazios"

    for texto in corpus:
        # Verifica se o texto é vazio (após a limpeza e remoção de espaços)
        if isinstance(texto, str) and texto.strip() == "":
            # Substitui o texto vazio pelo token placeholder
            corpus_corrigido.append(placeholder_token)
        else:
            corpus_corrigido.append(texto)

    # 2. VERIFICAÇÃO FINAL
    # Se o corpus_corrigido inteiro ainda estiver vazio (o que é raro) ou for None
    if not corpus_corrigido:
        # Retorna uma matriz vazia ou levanta um erro
        print("Aviso: O corpus está vazio mesmo após o tratamento.")
        return np.array([])

        # 3. APLICAÇÃO DO TF-IDF
    vectorizer = TfidfVectorizer(
        dtype=np.float32,
        analyzer='word',
        use_idf=True,
        norm='l2',
        stop_words=None,
        min_df=1  # Garante que até o placeholder seja incluído
    )

    X = vectorizer.fit_transform(corpus_corrigido)
    return X


def define_keywords(post):
    k = keywords.keywords(post[full_text_col], scores=True, language='english')
    k = [(a[0],sigmoid(a[1])) for a in k]
    return k

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def aplica_k_means(X,n_clusters):
    kmeans = KMeans(n_clusters=n_clusters, random_state=0, n_init=10).fit(X)
    return kmeans

def pegar_posts_cluster_text(clustering, df):
    #retira os outliers
    labels = [l for l in clustering.labels_ if l > -1]
    clusters = set(labels)
    dados = []
    posts_cluster = []
    text = ''
    for cluster in clusters:
        indices = np.where(clustering.labels_ == cluster)
        for indice in np.nditer(indices):
            posts_cluster.append(df.iloc[indice])
        #ordena por data antes de adicionar na lista
        posts_cluster.sort(key=lambda x: x.created_at, reverse=False)
        dados.append(posts_cluster)
        posts_cluster = []
    return dados

#retorna a lista de keywords de cada post do cluster
def pegar_keywords_posts(posts):
    keyword_list = []
    for post in posts:
        keywords_ = define_keywords(post)
        keyword_list.append(keywords_)
    return keyword_list

def compare_similarity(post1, post2):
    list_post1 = list(zip(*post1))[0]
    list_post2 = list(zip(*post2))[0]
    str_1 = ''
    str_2 = ''
    for st in list_post1:
        str_1 += ' ' + st
    for st in list_post2:
        str_2 += ' ' + st

    doc1 = nlp(str_1)
    doc2 = nlp(str_2)
    return doc1.similarity(doc2)

def get_str_keywords(post1):
    list_post1 = list(zip(*post1))[0]
    str_1 = ''
    for st in list_post1:
        str_1 += ' ' + st
    return str_1

def compare_similarity_str(str1, str2):
    doc1 = nlp(str1)
    doc2 = nlp(str2)
    return doc1.similarity(doc2)

def transform_array_into_text(list_post1):
    str_1 = ''
    for st in list_post1:
        str_1 += ' ' + st
    return str_1

def agrupar_keywords_cluster(eventos_novos_cluster):
    keywords = ''
    for cluster in eventos_novos_cluster:
        for eventos in cluster:
            k_ = eventos[1]
            keywords_l = list(zip(*k_))[0]
            for k in keywords_l:
                keywords += ' ' + k
    return keywords

#retorna a lista de keywords de cada post dos clusters da semana
def pegar_keywords_posts_week(clustering, df):
    keywords_week = []
    # retira os outliers
    labels = [l for l in clustering.labels_ if l > -1]
    clusters = set(labels)
    dados = []
    text = ''
    keywords_cluster = []
    for cluster in clusters:
        indices = np.where(clustering.labels_ == cluster)
        for indice in np.nditer(indices):
            keywords_cluster.append(pegar_keywords_post(df.iloc[indice]))
        keywords_week.append(keywords_cluster)
        keywords_cluster = []
    return keywords_week

#retorna a lista de keywords de cada post do cluster
def pegar_keywords_post(post):
    return define_keywords(post)

def prepara_lista_week(keyword_list_week):
    lista = []
    for _,  week in enumerate(keyword_list_week):
        for _, cluster in enumerate(week):
            for _, tupla in enumerate(cluster):
                lista.append(tupla)
    return lista

def pega_cluster_semana(clustering, clusters_semana):
    labels = [l for l in clustering.labels_ if l > -1]
    clusters = set(labels)
    clusters_semana.append(len(clusters))

def pega_eventos_semana(qtd, eventos_semana):
    eventos_semana.append(qtd)


def Jaccard_Similarity(doc1, doc2):
    str_1 = ''
    str_2 = ''
    for st in doc1:
        str_1 += ' ' + st
    for st in doc2:
        str_2 += ' ' + st

    # List the unique words in a document
    words_doc1 = set(str_1.lower().split())
    words_doc2 = set(str_2.lower().split())

    # Find the intersection of words list of doc1 & doc2
    intersection = words_doc1.intersection(words_doc2)

    # Find the union of words list of doc1 & doc2
    union = words_doc1.union(words_doc2)

    # Calculate Jaccard similarity score
    # using length of intersection set divided by length of union set
    return float(len(intersection)) / len(union)

def get_embeddings(text):
    return modelSBert.encode(text)

def juntar_eventos(eventos_novos_geral):
    eventos = []
    for cluster in eventos_novos_geral:
        for evento in cluster:
            eventos.append(evento[0])
    return eventos