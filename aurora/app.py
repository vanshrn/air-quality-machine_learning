from flask import Flask, request, render_template, url_for
import pickle

app = Flask(__name__)

# Load your custom Aurora IoT trained model brain
model = pickle.load(open('aurora_model.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/predict', methods=['POST'])
def predict():
    AQI_predict = None
    if request.method == 'POST':
        # 1. Extract the 3 hardware variables matching your home.html input 'name' tags
        temp = float(request.form["Temperature"])
        humidity = float(request.form["Humidity"])
        gas = float(request.form["Gas_Level"])
        
        # 2. Package inputs into a 2D array [[Temp, Humidity, Gas]] and predict
        prediction_array = model.predict([[temp, humidity, gas]])
        
        # 3. Clean up the prediction array output to pass a single formatted value
        AQI_predict = round(prediction_array[0], 2)
    
    # 4. Pass the calculated prediction output straight to your results template
    return render_template('result.html', prediction=AQI_predict)

if __name__ == '__main__':
    app.run(debug=True)