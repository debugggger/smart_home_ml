import requests
import json
import pandas as pd
import sys
import os
from datetime import datetime
import argparse
from pathlib import Path
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np
import io


class ModelClient:
    def __init__(self, base_url="http://localhost:8080"):
        self.base_url = base_url

    def health_check(self):
        try:
            response = requests.get(f"{self.base_url}/health", timeout=5)
            return response.json()
        except requests.exceptions.ConnectionError:
            print(f"Не удалось подключиться к сервису")
            return None
        except Exception as e:
            print(f"Ошибка: {e}")
            return None

    def get_model_info(self):
        try:
            response = requests.get(f"{self.base_url}/model/info")
            return response.json()
        except Exception as e:
            print(f"Ошибка: {e}")
            return None

    def predict_single(self, timestamp, sensor_value=0):
        data = {
            "timestamp": timestamp,
            "sensor_value": sensor_value
        }
        try:
            response = requests.post(
                f"{self.base_url}/predict",
                json=data,
                timeout=10
            )
            return response.json()
        except Exception as e:
            print(f"Ошибка: {e}")
            return None

    def predict_csv(self, csv_file):
        try:
            with open(csv_file, 'rb') as f:
                response = requests.post(
                    f"{self.base_url}/predict/csv",
                    files={'file': f},
                    timeout=300
                )
            return response.json()
        except FileNotFoundError:
            print(f"Файл не найден")
            return None
        except Exception as e:
            print(f"Ошибка: {e}")
            return None


class CommandLineClient:
    def __init__(self):
        self.client = ModelClient()

    def check_service(self):
        health = self.client.health_check()
        if health:
            print(f"Сервис доступен")
            print(f"Модель загружена: {'Да' if health.get('model_loaded') else 'Нет'}")
            return True
        else:
            print("Сервис недоступен")
            return False

    def show_model_info(self):
        info = self.client.get_model_info()
        if info and info.get('model_loaded'):
            print("Информация о модели:")
            print(f"Классы: {', '.join(info.get('classes', []))}")
            print(f"Признаков: {info.get('features_count', 0)}")
        elif info:
            print("Модель не загружена")
        return info

    def predict_from_csv(self, csv_file):
        if not os.path.exists(csv_file):
            print(f"Файл не найден")
            csv_files = list(Path('.').glob('*.csv'))
            if csv_files:
                print("Доступные CSV файлы:")
                for file in csv_files:
                    print(f"  - {file.name}")
            return

        print("Отправка данных...")
        result = self.client.predict_csv(csv_file)

        if result and result.get('success'):
            print(f"Обработано записей: {result.get('results_count', 0)}")

            if 'download_url' in result:
                try:
                    full_url = f"{self.client.base_url}{result['download_url']}"
                    response = requests.get(full_url, timeout=10)

                    filename = f"predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
                    with open(filename, 'wb') as f:
                        f.write(response.content)
                    print(f"Результаты сохранены в {filename}")
                except Exception as e:
                    print(f"Ошибка скачивания: {e}")
        elif result:
            print(f"Ошибка: {result.get('error', 'Unknown error')}")

    def validate_model(self, csv_file):
        """Валидация модели с реальными метками"""
        if not os.path.exists(csv_file):
            print(f"Файл не найден")
            return

        try:
            df = pd.read_csv(csv_file)
            if 'event' not in df.columns:
                print("Файл должен содержать колонку 'event'")
                return
        except Exception as e:
            print(f"Ошибка чтения файла: {e}")
            return

        print(f"Загружено записей: {len(df)}")
        print("Отправка на предсказание...")

        temp_df = df.drop(columns=['event'], errors='ignore')
        temp_file = f"temp_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        temp_df.to_csv(temp_file, index=False)

        result = self.client.predict_csv(temp_file)
        os.remove(temp_file)

        if not result or not result.get('success'):
            print(f"Ошибка получения предсказаний")
            return

        if 'download_url' not in result:
            print("Нет ссылки на результаты")
            return

        try:
            full_url = f"{self.client.base_url}{result['download_url']}"
            response = requests.get(full_url, timeout=10)

            # Исправление: используем io.StringIO вместо pandas.compat.StringIO
            predictions_df = pd.read_csv(io.StringIO(response.content.decode('utf-8')))
        except Exception as e:
            print(f"Ошибка получения предсказаний: {e}")
            return

        print("\n" + "=" * 50)
        print("РЕЗУЛЬТАТЫ ВАЛИДАЦИИ")
        print("=" * 50)

        # Простое объединение по индексу (предполагаем одинаковый порядок)
        if len(df) == len(predictions_df):
            merged = df.copy()
            merged['predicted_event'] = predictions_df['predicted_event']
        else:
            # Если размеры разные, пробуем объединить по timestamp
            try:
                predictions_df['timestamp'] = pd.to_datetime(predictions_df['timestamp'])
                df['timestamp'] = pd.to_datetime(df['timestamp'])
                merged = pd.merge(df, predictions_df[['timestamp', 'predicted_event']], on='timestamp')
            except:
                print("Не удалось объединить данные")
                return

        y_true = merged['event']
        y_pred = merged['predicted_event']

        classes = sorted(set(y_true.unique()) | set(y_pred.unique()))
        cm = confusion_matrix(y_true, y_pred, labels=classes)

        print(f"\nМатрица ошибок:")
        cm_df = pd.DataFrame(cm, index=classes, columns=classes)
        print(cm_df.to_string())

        print(f"\nОтчет классификации:")
        print(classification_report(y_true, y_pred, target_names=classes))

        accuracy = np.trace(cm) / np.sum(cm)
        print(f"Общая точность: {accuracy:.3f}")

        output_file = f"validation_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        merged.to_csv(output_file, index=False)
        print(f"\nРезультаты сохранены в: {output_file}")

    def show_help(self):
        print("""
Команды:
  --predict-csv FILE     Предсказание из CSV файла
  --validate FILE        Валидация модели с реальными метками
  --single TIMESTAMP VALUE  Одиночное предсказание
  --info                 Информация о модели
  --health               Проверка сервиса
  --help                 Справка
        """)

    def run(self):
        parser = argparse.ArgumentParser(description='Клиент для сервиса предсказания', add_help=False)
        parser.add_argument('--predict-csv', type=str, help='CSV для предсказания')
        parser.add_argument('--validate', type=str, help='CSV для валидации с метками')
        parser.add_argument('--single', nargs=2, metavar=('TIMESTAMP', 'VALUE'), help='Одиночное предсказание')
        parser.add_argument('--info', action='store_true', help='Информация о модели')
        parser.add_argument('--health', action='store_true', help='Проверка сервиса')
        parser.add_argument('--help', action='store_true', help='Справка')

        if len(sys.argv) == 1:
            self.show_help()
            return

        try:
            args = parser.parse_args()
        except SystemExit:
            self.show_help()
            return

        if args.help:
            self.show_help()
        elif args.health:
            self.check_service()
        elif args.info:
            self.show_model_info()
        elif args.predict_csv:
            self.predict_from_csv(args.predict_csv)
        elif args.validate:
            self.validate_model(args.validate)
        elif args.single:
            timestamp, sensor_value = args.single
            try:
                sensor_value = int(sensor_value)
                result = self.client.predict_single(timestamp, sensor_value)
                if result and result.get('success'):
                    print(f"Событие: {result.get('predicted_class', 'N/A')}")
                    print(f"Вероятность: {result.get('confidence', 0):.3f}")
                elif result:
                    print(f"Ошибка: {result.get('error', 'Unknown error')}")
            except ValueError:
                print("Ошибка: sensor_value должен быть числом")
        else:
            self.show_help()


def main():
    client = CommandLineClient()
    client.run()


if __name__ == "__main__":
    main()