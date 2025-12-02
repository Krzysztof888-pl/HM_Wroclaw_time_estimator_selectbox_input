import streamlit as st
import pandas as pd   # type: ignore
from pycaret.regression import load_model, predict_model # type: ignore
import plotly.express as px  # type: ignore
import plotly.graph_objects as go

st.set_page_config(page_title="🏃‍♂️⏱️ Półmaraton Wrocławski v2 - estymacja czasu", layout="wide")

# Funkcje pomocnicze
def convert_time_to_seconds(time):
    if pd.isnull(time) or time in ['DNS', 'DNF']:
        return None
    time = time.split(':')
    return int(time[0]) * 3600 + int(time[1]) * 60 + int(time[2])

def convert_seconds_to_time_str(seconds):
    if seconds is None:
        return "Brak danych"
    else:
        return f"{int(seconds//3600):02d}:{int((seconds%3600)//60):02d}:{int(seconds%60):02d}"

# Jednorazowo Pobieramy dane historyczne z pliku CSV
@st.cache_data
def get_hm_time_df():
    return pd.read_csv('hm_TIME_total_df.csv', sep=';', index_col=False)

hm_TIME_df = get_hm_time_df()

# Jednorazowo ładujemy model ML
MODEL_NAME = '2023_2024_HM_model_v1'

@st.cache_data
def get_model():
    return load_model(MODEL_NAME)

model = get_model()

# ---------------------------------------------------------------------- 
#### Główna część aplikacji
st.header("Aplikacja do estymacji czasu ukończenia Półmaratonu Wrocławskiego na podstawie danych historycznych \U0001F3C3 \U000023F1")
st.subheader("Powiedz nam coś o sobie")
st.markdown("Napisz kilka informacji o sobie, a my spróbujemy oszacować Twój czas ukończenia półmaratonu oraz znajdziemy osoby, które osiągnęły podobny czas. Pokażemy ich tempo na poszczególnych etapach biegu. Podaj informacje o Twoim **wieku, płci oraz czasie na 5 km w półmaratonie**. Oszacowany wynik potraktujmy jako punkt wyjścia do planowania tempa na trasie półmaratonu Wrocławskiego.")

# Formularz do wprowadzenia danych przez użytkownika
c0, c1 = st.columns(2)
# Płeć
with c0:
    gender = st.radio("Płeć", ['M', 'K'])
# Wiek
with c1:
    age = st.selectbox("Wiek", list(range(17, 81)))

st.write("**Wybierz czas na 5 km**:")
c2, c3 = st.columns(2)
# Ilość minut
with c2:
    minuty_5km = st.selectbox("minuty", list(range(9, 60)))
# Ilość sekund
with c3:
    sekundy_5km = st.selectbox("sekundy", list(range(0, 60)))

czas_na_5_km = f"00:{minuty_5km:02d}:{sekundy_5km:02d}"

# Konwersja str na sekundy
czas_na_5_km_sec = convert_time_to_seconds(czas_na_5_km)

person_df = pd.DataFrame([
    {
            'Płeć': gender,
            'Wiek': age,
            '5 km Czas': czas_na_5_km_sec,
    }
    ])

predicted_time_df = predict_model(model, data=person_df)

# Przygotowanie danych/df do wyświetlenia użytkownikowi
show_to_user_predicted_df = predicted_time_df.copy()
show_to_user_predicted_df["Szacowany czas ukończenia półmaratonu w sekundach"] = show_to_user_predicted_df["prediction_label"]
show_to_user_predicted_df["Szacowany czas ukończenia półmaratonu"] = show_to_user_predicted_df["Szacowany czas ukończenia półmaratonu w sekundach"].apply(convert_seconds_to_time_str)
show_to_user_predicted_df["5 km Czas"] = show_to_user_predicted_df["5 km Czas"].apply(convert_seconds_to_time_str)
show_to_user_predicted_df.drop(columns=["prediction_label", "Szacowany czas ukończenia półmaratonu w sekundach"], inplace=True)
show_to_user_predicted_df.rename(columns={"5 km Czas": "Czas na 5 km"}, inplace=True)
show_to_user_predicted_df["Wiek"] = show_to_user_predicted_df["Wiek"].astype(str)

st.header(f"Szacowany czas ukończenia półmaratonu Wrocławskiego to: 🏃‍♂️⏱️___ {show_to_user_predicted_df['Szacowany czas ukończenia półmaratonu'].iloc[0]} ___🏃‍♂️⏱️")
st.write("**Podsumowanie predykcji**:")
st.dataframe(show_to_user_predicted_df, hide_index=True)

# Tabelka z najlepszymi czasami w formacie stringowym
st.write("**Najlepsze czasy:**")
st.dataframe(hm_TIME_df[["Płeć", "Wiek", "5 km Czas", "0-5 km Tempo_MIN_per_1km", "5-10 km Tempo_MIN_per_1km", "10-15 km Tempo_MIN_per_1km", "15-20 km Tempo_MIN_per_1km", "20-finish km Tempo_MIN_per_1km", "Czas"]].head(3), hide_index=True)

# Tabelka z filtrowaniem dla użytkownika
# Porównanie z 14 sąsiednimi wynikami historycznymi
user_time_sec = int(predicted_time_df["prediction_label"].iloc[0])
hm_TIME_df_sorted = hm_TIME_df.sort_values("Czas_SEC")
lepsze = hm_TIME_df_sorted[hm_TIME_df_sorted["Czas_SEC"] < user_time_sec].tail(7)
gorsze = hm_TIME_df_sorted[hm_TIME_df_sorted["Czas_SEC"] >= user_time_sec].head(7)
porownanie_df = pd.concat([lepsze, gorsze])
porownanie_df = porownanie_df.sort_values("Czas_SEC")

st.write("**Porównanie Twojego wyniku z 14 sąsiednimi historycznymi rezultatami:**")
st.dataframe(porownanie_df[["Płeć", "Wiek", "5 km Czas", "0-5 km Tempo_MIN_per_1km", "5-10 km Tempo_MIN_per_1km", "10-15 km Tempo_MIN_per_1km", "15-20 km Tempo_MIN_per_1km", "20-finish km Tempo_MIN_per_1km", "Czas"]], hide_index=True)

# Wykres liniowy tempa na poszczególnych odcinkach dla 14 sąsiednich wyników historycznych z porownanie_df
tempo_sec_cols = [
    "0-5 km Tempo_SEC",
    "5-10 km Tempo_SEC",
    "10-15 km Tempo_SEC",
    "15-20 km Tempo_SEC",
    "20-finish km Tempo_SEC"
]
tempo_label_cols = [
    "Odcinek 0-5 km",
    "Odcinek 5-10 km",
    "Odcinek 10-15 km",
    "Odcinek 15-20 km",
    "Odcinek 20-finish km"
]

fig = go.Figure()

for idx, row in porownanie_df.iterrows():
    y_sec = [row[col] for col in tempo_sec_cols]
    y_str = [convert_seconds_to_time_str(sec) for sec in y_sec]
    fig.add_trace(go.Scatter(
        x=tempo_label_cols,
        y=y_sec,
        mode='lines+markers',
        name=f"Wiek: {row['Wiek']}, Płeć: {row['Płeć']}, Czas: {row['Czas']}s",
        text=y_str,
        hovertemplate='<b>%{x}</b><br>Średnie Tempo Odcinka: %{text}<extra></extra>'
    ))

# Oblicz min_tick i max_tick do osi Y
all_ticks = [row[col] for idx, row in porownanie_df.iterrows() for col in tempo_sec_cols]
min_tick = int(min(all_ticks))
max_tick = int(max(all_ticks))

fig.update_layout(
    title="Tempo na poszczególnych odcinkach dla 14 sąsiednich wyników - średnia ilość czasu potrzebnego do przebiegnięcia 1 km w poszczególnych odcinkach półmaratonu",
    xaxis_title="Odcinki półmaratonu",
    yaxis_title="Tempo: średnia ilość czasu na 1 km",
    legend_title="Uczestnik",
    yaxis=dict(
        tickmode='array',
        tickvals=[int(min_tick + i*(max_tick-min_tick)//4) for i in range(5)],
        ticktext=[convert_seconds_to_time_str(int(min_tick + i*(max_tick-min_tick)//4)) for i in range(5)]
    )
)

st.plotly_chart(fig, use_container_width=True)