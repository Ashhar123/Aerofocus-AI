# AeroFocus AI

Smart predictive classroom ventilation system using an Arduino sensor node, a Degree-2 Polynomial Ridge Regression model, and a real-time Streamlit dashboard.

## Hardware Wiring (Arduino Uno/Nano)
| Component | Pin | Role |
| :--- | :--- | :--- |
| MQ-135 Gas Sensor | A0 | Analog CO2 / air quality sensing |
| DHT11 Sensor | D2 | Temperature & humidity |
| SG90 Servo Motor | D9 | Single motorized window flap |
| 5V Relay (Active-LOW) | D11 | Isolated trigger for 12V 6015 fan |

## Machine Learning Benchmark
- **Winning Model:** Degree-2 Polynomial Ridge Regression
- **Performance:** R2 = 0.9413, MAE = 35.41 s
- **Compared Against:** Linear Regression, Lasso, and ElasticNet

## Run Locally
```powershell
pip install -r requirements.txt
python -m streamlit run app.py --server.port 8501