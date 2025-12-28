# Detecção de Eventos em Fóruns da Dark e Surface Web

Este repositório contém o sistema desenvolvido para a detecção de eventos de cibersegurança, utilizando técnicas de Aprendizado de Máquina e Processamento de Linguagem Natural (PLN).

## 🚀 Estrutura do Projeto

O fluxo principal está na classe `Main`, que gerencia as seguintes etapas:

1. **Carga de Dados**: Importação dos dados coletados dos fóruns.
2. **Busca de Eventos**: Filtragem e identificação de eventos novos.
3. **Classificação**: Atribuição de relevância (Alta, Média ou Baixa) aos eventos detectados.

## 🛠️ Tecnologias Utilizadas

- **Linguagem**: Python 3.8
- **Bibliotecas Principais**:
    - `Gensim`: Modelagem de tópicos (LDA).
    - `Pandas`: Manipulação de dataframes.
    - `Scikit-learn`: Classificação de dados.
    - `Re`: Pré-processamento via expressões regulares.

## 🔧 Como Executar
Siga os passos abaixo para configurar o ambiente e rodar a detecção de eventos:

1. **Clonar o Repositório**
Abra o terminal e execute o comando:
```bash
git clone https://github.com/rodrigobernabesilveira/deteccao-eventos-dark-surface.git
```

2. **Instalação das Dependências**
Instale as bibliotecas necessárias:
```bash
pip install -r requirements.txt
python -m spacy download en_core_web_md
```

3. **Execução do Sistema**
Execute o comando:
```bash
python main.py
```