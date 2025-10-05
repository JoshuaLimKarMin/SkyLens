# SkyLens — Climate Probability Dashboard

SkyLens is a Streamlit app that shows probabilities for extreme weather conditions (Very Hot, Very Cold, Very Rainy, Very Windy) using NASA POWER historical data and OpenWeather forecasts.

## Features

- Search by city/place
- View probabilities for selected days
- See trends and download results as CSV
- Interactive map for location

## Requirements

- Python 3.8+
- Streamlit
- pandas
- numpy
- requests
- geopy
- plotly

Install dependencies:

```sh
pip install -r requirements.txt
```

## Usage

1. Rename a `sample.env` to `.env`.
1. Replace `YOUR API KEY HERE` in `OPENWEATHER_KEY` with your OpenWeather API key.
2. Run the app:

```sh
streamlit run SkyLens.py
```

3. Enter a location, select dates, and click "Get probabilities".

## License

MIT License