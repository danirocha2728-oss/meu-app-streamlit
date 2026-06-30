# Bibliotecas importadas:
# Streamlit para interface web, Pandas e Numpy para manipulação de dados, Matplotlib e Plotly para visualização, Scikit-learn para regressão linear, e datetime para registro de eventos.
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from datetime import datetime

def log_evento(mensagem):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] [USER ACTION] {mensagem}")

st.set_page_config(page_title="Previsor de Demanda - Regressão Linear", layout="wide")
st.title("📦 Sistema de Previsão de Demanda Comercial")
st.subheader("Planejamento e Controle de Produção via Regressão Linear")

if 'dados_vendas' not in st.session_state:
    st.session_state.dados_vendas = [5.0, 4.0, 7.0, 6.0, 9.0]
    print("[SISTEMA] Inicializando histórico padrão de vendas: [5, 4, 7, 6, 9]")

st.sidebar.header("📥 Histórico de Vendas")

with st.sidebar.form(key="form_adicionar_vendas"):
    proxima_semana = len(st.session_state.dados_vendas) + 1
    st.write(f"### Inserir Dados da Semana {proxima_semana}")
    novas_vendas = st.number_input("Quantidade Vendida:", min_value=0.0, value=0.0, step=1.0)
    botao_enviar = st.form_submit_button(label="Registrar Semana")
    
    if botao_enviar:
        st.session_state.dados_vendas.append(novas_vendas)
        log_evento(f"Registrou {novas_vendas} unidades vendidas para a Semana {proxima_semana}.")

semanas_futuras = st.sidebar.slider("🔮 Semanas para projetar no futuro:", min_value=1, max_value=12, value=3)

if st.sidebar.button("🧹 Resetar Histórico"):
    st.session_state.dados_vendas = []
    log_evento("Resetou todo o histórico de demanda.")
    st.rerun()

semanas_indices = list(range(1, len(st.session_state.dados_vendas) + 1))
df = pd.DataFrame({
    'Semana': semanas_indices,
    'Demanda_Real': st.session_state.dados_vendas
})

col1, col2 = st.columns([1, 2])

with col1:
    st.write("### 📋 Histórico Registrado")
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.write(f"**Semanas mapeadas:** {len(df)}")

with col2:
    st.write("### ⚙️ Projeção Estatística")
    
    if len(df) < 2:
        st.warning("⚠️ Forneça o histórico de pelo menos 2 semanas para calcular a tendência de demanda.")
    else:
        # ------------------------------------------------------------
# Permite ao usuário escolher quais modelos serão utilizados.
# multiselect permite selecionar um ou vários modelos ao mesmo tempo.
# ------------------------------------------------------------
        modelos_escolhidos = st.multiselect(
        "Escolha os modelos estatísticos",
    [
        "Regressão Linear",
        "Regressão Polinomial",
        "Média Móvel",
        "Suavização Exponencial"
    ],
    default=["Regressão Linear"]
)
        if st.button("📈 Gerar Previsão de Demanda"):
            log_evento(f"Executando modelo de previsão. Janela de projeção futura: +{semanas_futuras} semanas.")
            
            X_hist = df[['Semana']].values
            y_hist = df['Demanda_Real'].values
            
            modelo = LinearRegression()
            modelo.fit(X_hist, y_hist)
            
            y_hist_pred = modelo.predict(X_hist)
            df['Tendencia_Historica'] = y_hist_pred
            
            ult_semana = semanas_indices[-1]
            semanas_futuras_indices = list(range(ult_semana + 1, ult_semana + semanas_futuras + 1))
            X_futuro = np.array(semanas_futuras_indices).reshape(-1, 1)
            y_futuro_pred = modelo.predict(X_futuro)
            
            df_futuro = pd.DataFrame({
                'Semana': semanas_futuras_indices,
                'Demanda_Projetada': y_futuro_pred
            })
            
            coef_angular = modelo.coef_[0]
            intercepto = modelo.intercept_
            r2 = r2_score(y_hist, y_hist_pred)
            mse = mean_squared_error(y_hist, y_hist_pred)
            from sklearn.metrics import (
            mean_absolute_error,
            mean_squared_error,
            r2_score
            )
# ------------------------------------------------------------
# MAE - Erro Médio Absoluto
# Quanto menor, melhor.
# ------------------------------------------------------------
            mae = mean_absolute_error(y_hist, y_hist_pred)

# ------------------------------------------------------------
# MSE - Erro Quadrático Médio
# Penaliza erros maiores.
# Quanto menor, melhor.
# ------------------------------------------------------------
            mse = mean_squared_error(y_hist, y_hist_pred)

# ------------------------------------------------------------
# RMSE - Raiz do Erro Quadrático Médio
# Está na mesma unidade das vendas.
# Quanto menor, melhor.
# ------------------------------------------------------------
            rmse = np.sqrt(mse)
            
            print("\n" + "="*50)
            print(f"[PREVISÃO DE DEMANDA GERADA] {datetime.now()}")
            print(f"-> Equação de Produção: Demanda = {coef_angular:.4f} * Semana + ({intercepto:.4f})")
            print(f"-> Ritmo de Crescimento: {coef_angular:.2f} unidades/semana")
            print(f"-> Confiança do Histórico (R²): {r2:.4f}")
            print("-> Projeções Próximas Semanas:")
            for sem, proj in zip(semanas_futuras_indices, y_futuro_pred):
                print(f"   Semana {sem}: {proj:.2f} unidades")
            print("="*50 + "\n")
            
            st.success("Modelo de previsão gerado com sucesso!")
            
            m1,m2,m3,m4,m5 = st.columns(5)

            m1.metric("MAE", f"{mae:.2f}")
            m2.metric("MSE", f"{mse:.2f}")
            m3.metric("RMSE", f"{rmse:.2f}")
            m4.metric("R²", f"{r2:.3f}")
            m5.metric("Crescimento", f"{coef_angular:+.2f}")

            resultados_modelos = []

            resultados_modelos.append({
            "Modelo": "Regressão Linear",
            "MAE": mae,
            "MSE": mse,
            "RMSE": rmse,
            "R²": r2
            })

            df_metricas = pd.DataFrame(resultados_modelos)

            st.write("## Comparação dos Modelos")

            st.dataframe(
            df_metricas.sort_values("RMSE"),
            use_container_width=True
            )

# ------------------------------------------------------------
# Seleciona automaticamente o modelo com menor RMSE.
# Quanto menor o RMSE, melhor costuma ser o ajuste.
# ------------------------------------------------------------
            melhor_modelo = df_metricas.sort_values("RMSE").iloc[0]
            st.info(
                f"""
            ### 💡 Sugestão ao administrador

            Com base nas métricas calculadas, recomenda-se utilizar o modelo:

            **{melhor_modelo['Modelo']}**

            Motivos:

            • Menor RMSE: {melhor_modelo['RMSE']:.2f}

            • MAE: {melhor_modelo['MAE']:.2f}

            • MSE: {melhor_modelo['MSE']:.2f}

            Este modelo apresentou o menor erro de previsão considerando o histórico informado, sendo o mais indicado para apoiar o planejamento da produção.
            
            • A demanda projetada para as próximas semanas é de aproximadamente {y_futuro_pred.mean().astype(int)} unidades por semana, com tendência de crescimento de {coef_angular:.2f} unidades/semana.
            Isso significa que, se a tendência continuar, a produção deve ser ajustada para atender a essa demanda crescente.

            """ 

            )

            st.write("#### 🔮 Próximas Entregas Planejadas")
            st.dataframe(df_futuro, use_container_width=True, hide_index=True)
            
            st.write("### 📈 Gráfico de Tendência e Expansão (Plotly)")
            fig_plotly = go.Figure()
            fig_plotly.add_trace(go.Scatter(x=df['Semana'], y=df['Demanda_Real'], mode='markers+lines', name='Histórico Real', marker=dict(size=10, color='blue')))
            fig_plotly.add_trace(go.Scatter(x=df['Semana'], y=df['Tendencia_Historica'], mode='lines', name='Linha de Tendência', line=dict(dash='dash', color='gray')))
            fig_plotly.add_trace(go.Scatter(x=df_futuro['Semana'], y=df_futuro['Demanda_Projetada'], mode='markers+lines', name='Previsão Futura', line=dict(color='red'), marker=dict(size=10, symbol='diamond', color='red')))
            
            fig_plotly.update_layout(title="Análise Estatística de Demanda", xaxis_title="Semanas", yaxis_title="Quantidade de Roupas", hovermode="x unified")
            st.plotly_chart(fig_plotly, use_container_width=True)
            log_evento("Exibiu gráfico interativo de projeção de vendas via Plotly.")
            
            st.write("### 🖼️ Relatório Gráfico Estático (Matplotlib)")
            fig_plt, ax = plt.subplots(figsize=(8, 4))
            ax.plot(df['Semana'], df['Demanda_Real'], 'bo-', label='Vendas Reais')
            ax.plot(df['Semana'], df['Tendencia_Historica'], 'g--', label='Ajuste de Tendência')
            ax.plot(df_futuro['Semana'], df_futuro['Demanda_Projetada'], 'rD-', label='Previsão de Demanda')
            ax.set_xlabel('Linha do Tempo (Semanas)')
            ax.set_ylabel('Volume de Roupas')
            ax.set_title('Modelo Estático de Previsão de Estoque')
            ax.grid(True, linestyle=':', alpha=0.6)
            ax.legend()
            
            st.pyplot(fig_plt)
            log_evento("Exibiu gráfico estático de produção via Matplotlib.")
            
            with st.expander("Entenda as métricas de avaliação"):

                st.markdown("""
### MAE
Representa o erro médio absoluto das previsões.

Quanto menor, melhor.

---

### MSE

Penaliza erros grandes.

Quanto menor, melhor.

---

### RMSE

Mostra o erro médio na mesma unidade das vendas.

É uma das métricas mais utilizadas para previsão de demanda.

Quanto menor, melhor.

---

### R²

Indica quanto da variação dos dados é explicada pelo modelo.

Quanto mais próximo de 1, melhor.
""") 