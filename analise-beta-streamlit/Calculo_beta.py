# app.py
import yfinance as yf
import statsmodels.api as sm
from datetime import datetime, timedelta
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

# ==============================
# CONFIGURAÇÃO STREAMLIT
# ==============================
st.set_page_config(page_title="Análise de Beta", layout="wide")

st.title("📊 Análise de Beta de Ações")
st.markdown("Insira os parâmetros abaixo para calcular o **Beta** e visualizar os gráficos.")

# ==============================
# INPUTS DO USUÁRIO
# ==============================
acao = st.text_input("Digite o ticker da ação (Yahoo Finance)", "CAMB3.SA")
indice = st.text_input("Digite o índice de referência (Yahoo Finance)", "^BVSP")
dias = st.number_input("Período de análise (em dias)", min_value=30, max_value=3650, value=730, step=30)

# ==============================
# DOWNLOAD DE DADOS
# ==============================
if st.button("Calcular Beta"):
    fim = datetime.now()
    inicio = fim - timedelta(days=dias)

    ativos = [acao, indice]

    st.write(f"🔄 Baixando dados de `{acao}` e `{indice}` de {inicio.date()} até {fim.date()}...")
    dados_cotacoes = yf.download(
        tickers=ativos,
        start=inicio,
        end=fim,
        auto_adjust=False
    )['Adj Close']

    # Checagem
    if dados_cotacoes.isnull().all().any():
        st.error("Erro ao baixar dados. Verifique se os tickers estão corretos.")
    else:
        # ==============================
        # CÁLCULO DE RETORNOS
        # ==============================
        retornos_diarios = dados_cotacoes.pct_change().dropna()
        x = retornos_diarios[indice]
        y = retornos_diarios[acao]

        # Regressão Linear
        X = sm.add_constant(x)
        model = sm.OLS(y, X).fit()

        beta = round(model.params.iloc[1], 4)
        variacao_explicada = round(model.rsquared, 4) * 100

        st.subheader("📌 Resultados da Regressão")
        st.write(f"**Beta da {acao}:** {beta}")
        st.write(f"**{round(variacao_explicada, 2)}%** da variação nos retornos da {acao} é explicada pelo índice {indice}.")
        st.text(model.summary())

        # ==============================
        # GRÁFICO RETORNO ACUMULADO
        # ==============================
        retornos_acumulados = (1 + retornos_diarios).cumprod() - 1

        st.subheader("📈 Retorno Acumulado")
        fig1, ax1 = plt.subplots(figsize=(12,6))
        retornos_acumulados.plot(ax=ax1)
        ax1.set_title(f"Retorno Acumulado - {acao} vs {indice}")
        ax1.grid(True)
        st.pyplot(fig1)

        # ==============================
        # GRÁFICO DISPERSÃO (BETA)
        # ==============================
        st.subheader("📉 Gráfico de Dispersão com Regressão (Beta)")
        fig2, ax2 = plt.subplots(figsize=(10,6))
        sns.regplot(x=x, y=y, line_kws={"color": "red"}, scatter_kws={'alpha': 0.5}, ax=ax2)
        ax2.set_title(f'Gráfico de Dispersão - {acao} vs {indice} (Beta)')
        ax2.set_xlabel(f'Retornos do {indice}')
        ax2.set_ylabel(f'Retornos da {acao}')
        ax2.text(x.min(), y.max(), f'Beta = {beta:.2f}', color='red', fontsize=12)
        ax2.grid(True)
        st.pyplot(fig2)

