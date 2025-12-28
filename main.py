import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
import matplotlib.pyplot as plt
import time
from operator import itemgetter

import spacy
import en_core_web_md
from spacy import load
from collections import defaultdict
import nltk
from nltk.cluster.util import cosine_distance
from classificacao import classificar
from metodos_principais import *
from preprocessamento import preprocess_text
import os
os.environ["OMP_NUM_THREADS"] = "1"

# Carregar base de dados
df = pd.read_csv('./dwenglish.csv')

df['title'] = df['title'].astype(str)
df['content'] = df['content'].astype(str)
df['created_at'] = pd.to_datetime(df["created_at"])

full_text_col = 'full_text'
required_columns = ["title", "content", full_text_col]
df[full_text_col] = df["title"] + " " + df["content"]

# Aplicar a função de pré-processamento à df[full_text_col]
df[full_text_col] = df[full_text_col].apply(preprocess_text)

#pegando de 2020 pra frente
df_ = df.loc[(df['created_at'] >= '2020-01-01')]

#divide o dataframe em periodos de 1 semana
df_.sort_values(by='created_at', ascending = True, inplace = True)
g = df_.groupby(pd.Grouper(key='created_at', freq='W'))
dfs = [group for _,group in g]
dfs = [df for df in dfs if len(df) > 0]

cs_thresold = 0.3
eventos_novos_geral = []
keyword_list_week = []
clusters_semana = []
eventos_semana = []
qtd_eventos_semana = 0

# METODO PRINCIPAL PARA A BUSCA DE EVENTOS
start = time.time()
for idx, df_ in enumerate(dfs):
    keywords_week = []
    df_ = df_.reset_index(drop=True)
    corpus = df_[full_text_col]
    n_clusters = 3  # default
    # sbert
    X = get_embeddings(corpus)
    # tf_idf
    #X = aplica_tfidf(corpus)

    if X.shape[0] < 3:
        n_clusters = X.shape[0]

    clustering = aplica_k_means(X, n_clusters)
    pega_cluster_semana(clustering, clusters_semana)

    # se for primeira semana, somente pega as keywords
    if idx == 0:
        keyword_list_week = pegar_keywords_posts_week(clustering, df)
        continue

    posts_cluster = pegar_posts_cluster_text(clustering, df_)
    for cluster in posts_cluster:
        eventos_novos = []
        # pega as keywords dos posts do cluster
        keyword_list = pegar_keywords_posts(cluster)
        # calcula a similaridade por coseno
        for idx, keywords_ in enumerate(keyword_list):
            if len(keywords_) > 0 and len(keyword_list[idx - 1]) > 0:
                keyword_list_week_temp = prepara_lista_week(keyword_list_week)
                #cs = compare_similarity(keyword_list_week_temp, keywords_)
                cs = modelSBert.similarity(get_embeddings(get_str_keywords(keyword_list_week_temp)), get_embeddings(get_str_keywords(keywords_))).item()
                # cs = Jaccard_Similarity(get_str_keywords(keyword_list_week_temp), get_str_keywords(keywords_))
                if cs < cs_thresold:
                    eventos_novos.append([cluster[idx], keywords_])
        if len(eventos_novos) > 0:
            eventos_novos_geral.append(eventos_novos)
        qtd_eventos_semana += len(eventos_novos)
        keywords_week.append(keyword_list)

    # add na lista as keywords da semana atual para serem comparadas com os da semana seguinte
    keyword_list_week = []
    for kw in keywords_week:
        keyword_list_week.append(kw)
    pega_eventos_semana(qtd_eventos_semana, eventos_semana)
    qtd_eventos_semana = 0

end = time.time()
print(end - start)

# CLASSIFICACAO DOS EVENTOS ENCONTRADOS

#transforma a lista em dataframe
eventos = juntar_eventos(eventos_novos_geral)
df_eventos = pd.DataFrame(eventos)
df_eventos = df_eventos.fillna('')
df_eventos.sort_values(by='created_at', ascending = True, inplace = True)

df_eventos = classificar(df_eventos)
#apos a classificacao, dentro do dataframe tera uma coluna chamada Relevancia, com os valores: Baixa, Média ou Alta
percentuais_relevancia = df_eventos['Relevância'].value_counts(normalize=True) * 100
print(percentuais_relevancia)




