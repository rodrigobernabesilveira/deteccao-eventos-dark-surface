import pickle
import numpy as np
import pandas as pd

#carrega modelo
loaded_model = pickle.load(open("modelo_lgb_tfidf_unigram_ingles.pkl", 'rb'))

def classificar(df_eventos):
    with open('tfidf_vec_unigram_ingles.pkl', 'rb') as file:
        tfidf_vec_unigram = pickle.load(file)
    X_text = df_eventos['full_text']
    X_tfidf_unigram = tfidf_vec_unigram.transform(X_text)
    lgb_X_tfidf_unigram = X_tfidf_unigram.astype(np.float64)
    lgb_y_pred_tfidf_unigram = loaded_model.predict(lgb_X_tfidf_unigram)
    df_eventos = df_eventos.reset_index(drop=True)
    docs = df_eventos['full_text']
    for i, doc in enumerate(docs):
        df_eventos.loc[i, 'probability'] = lgb_y_pred_tfidf_unigram[i]

    faixas = [0, 0.3, 0.7, 1.0]
    nomes_faixas = ['Baixa', 'Média', 'Alta']
    df_eventos['Relevância'] = pd.cut(df_eventos['probability'], bins=faixas, labels=nomes_faixas, right=False)
    return df_eventos


