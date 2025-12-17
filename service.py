import numpy as np
from flask import Flask, request, jsonify
import pandas as pd
from datetime import datetime
import joblib
import os
from data_processor import SingleSensorDataProcessor
from model import SingleSensorClassifier
from config import Config

#from flask_cors import CORS

app = Flask(__name__)
#CORS(app)  # Разрешаем CORS для всех доменов


class ModelService:
    def __init__(self):
        self.processor = SingleSensorDataProcessor()
        self.classifier = SingleSensorClassifier(None, None)
        self.is_loaded = False
        self.load_model()

    def load_model(self):
        try:
            self.processor.load_preprocessors()
            self.classifier.load_model()
            self.is_loaded = True
            print("Модель и предобработчики успешно загружены")
            return True
        except Exception as e:
            print(f"Ошибка загрузки модели: {e}")
            self.is_loaded = False
            return False

    def predict_single(self, timestamp, sensor_value):

        if not self.is_loaded:
            return {
                'error': 'Model not loaded',
                'success': False
            }

        try:
            # Подготовка признаков
            features = self.processor.prepare_for_prediction(timestamp, sensor_value)
            features_scaled = self.processor.scaler.transform(features)

            # Предсказание
            result = self.classifier.predict_single(
                features_scaled,
                self.processor.label_encoder
            )

            if result:
                result.update({
                    'timestamp': timestamp,
                    'sensor_value': sensor_value,
                    'success': True
                })

            return result

        except Exception as e:
            print(f"Ошибка предсказания: {e}")
            return {
                'error': str(e),
                'success': False
            }

    def predict_batch(self, data_list):
        if not self.is_loaded:
            return {
                'error': 'Model not loaded',
                'success': False
            }

        results = []
        for item in data_list:
            timestamp = item.get('timestamp')
            sensor_value = item.get('sensor_value', 0)

            if timestamp is not None:
                result = self.predict_single(timestamp, sensor_value)
                if result.get('success'):
                    results.append(result)

        return {
            'predictions': results,
            'count': len(results),
            'success': True
        }


model_service = ModelService()


@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'ok',
        'model_loaded': model_service.is_loaded,
        'timestamp': datetime.now().isoformat()
    })


@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json

        if not data:
            return jsonify({
                'error': 'No data provided',
                'success': False
            }), 400

        # Проверяем тип запроса
        if 'timestamp' in data and isinstance(data['timestamp'], str):
            # Одиночное предсказание
            timestamp = data['timestamp']
            sensor_value = data.get('sensor_value', 0)

            result = model_service.predict_single(timestamp, sensor_value)

            if result.get('success'):
                return jsonify(result), 200
            else:
                return jsonify(result), 500

        elif 'data' in data and isinstance(data['data'], list):
            # Пакетное предсказание
            results = model_service.predict_batch(data['data'])

            if results.get('success'):
                return jsonify(results), 200
            else:
                return jsonify(results), 500
        else:
            return jsonify({
                'error': 'Invalid request format. Use {"timestamp": "...", "sensor_value": 1} for single prediction or {"data": [...]} for batch prediction',
                'success': False
            }), 400

    except Exception as e:
        return jsonify({
            'error': f'Internal server error: {str(e)}',
            'success': False
        }), 500


@app.route('/predict/csv', methods=['POST'])
def predict_csv():
    try:
        if 'file' not in request.files:
            return jsonify({
                'error': 'No file uploaded',
                'success': False
            }), 400

        file = request.files['file']

        if file.filename == '':
            return jsonify({
                'error': 'No file selected',
                'success': False
            }), 400

        if not file.filename.endswith('.csv'):
            return jsonify({
                'error': 'File must be CSV',
                'success': False
            }), 400

        # Чтение CSV
        df = pd.read_csv(file)

        # Проверка обязательных колонок
        required_columns = ['timestamp']
        for col in required_columns:
            if col not in df.columns:
                return jsonify({
                    'error': f'CSV must contain "{col}" column',
                    'success': False
                }), 400

        # Преобразование в список для предсказания
        data_list = []
        for _, row in df.iterrows():
            data_list.append({
                'timestamp': row['timestamp'],
                'sensor_value': row.get('sensor_value', 0)
            })

        # Пакетное предсказание
        results = model_service.predict_batch(data_list)

        if results.get('success'):
            # Создаем DataFrame с результатами
            predictions_df = pd.DataFrame([
                {
                    'timestamp': r['timestamp'],
                    'sensor_value': r['sensor_value'],
                    'predicted_event': r['predicted_class'],
                    'confidence': r.get('confidence', 0),
                    'note': r.get('note', '')
                }
                for r in results['predictions']
            ])

            # Сохраняем результаты во временный файл
            output_path = 'temp_predictions.csv'
            predictions_df.to_csv(output_path, index=False)

            return jsonify({
                'message': 'Prediction completed',
                'results_count': len(results['predictions']),
                'download_url': f'/download/{output_path}',
                'success': True
            }), 200
        else:
            return jsonify(results), 500

    except Exception as e:
        return jsonify({
            'error': f'Error processing CSV: {str(e)}',
            'success': False
        }), 500


@app.route('/download/<path:filename>', methods=['GET'])
def download_file(filename):
    """Скачивание файла с результатами"""
    try:
        from flask import send_file

        # Проверяем безопасность пути
        safe_path = os.path.join('', filename)
        if not os.path.exists(safe_path):
            return jsonify({
                'error': 'File not found',
                'success': False
            }), 404

        return send_file(safe_path, as_attachment=True)

    except Exception as e:
        return jsonify({
            'error': f'Error downloading file: {str(e)}',
            'success': False
        }), 500


@app.route('/model/info', methods=['GET'])
def model_info():
    """Информация о загруженной модели"""
    if not model_service.is_loaded:
        return jsonify({
            'model_loaded': False,
            'message': 'Model is not loaded'
        }), 503

    try:
        # Получаем информацию о классах
        classes = list(model_service.processor.label_encoder.classes_)

        return jsonify({
            'model_loaded': True,
            'model_path': Config.MODEL_FILE,
            'classes': classes,
            'features_count': len(
                model_service.processor.feature_columns) if model_service.processor.feature_columns else 0,
            'features': model_service.processor.feature_columns if model_service.processor.feature_columns else []
        }), 200

    except Exception as e:
        return jsonify({
            'model_loaded': True,
            'error': str(e)
        }), 500


if __name__ == '__main__':


    # Проверяем загрузку модели
    if model_service.is_loaded:
        print("Service ready!")
    else:
        print("Service started but model not loaded!")

    # Запускаем сервер
    app.run(host='0.0.0.0', port=8080, debug=True)