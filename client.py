import requests
import json
import pandas as pd
import sys
import os
from datetime import datetime, timedelta
import argparse
from pathlib import Path


class ModelClient:
    def __init__(self, base_url="http://localhost:8080"):
        self.base_url = base_url

    def health_check(self):
        try:
            response = requests.get(f"{self.base_url}/health", timeout=5)
            return response.json()
        except requests.exceptions.ConnectionError:
            print(f"Не удалось подключиться к сервису {self.base_url}")
            print("Убедитесь, что сервис запущен: docker-compose up service")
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
                headers={"Content-Type": "application/json"},
                timeout=10
            )
            return response.json()
        except Exception as e:
            print(f"Ошибка: {e}")
            return None

    def predict_batch_csv(self, csv_file):
        try:
            with open(csv_file, 'rb') as f:
                files = {'file': f}
                response = requests.post(
                    f"{self.base_url}/predict/csv",
                    files=files,
                    timeout=300
                )
            return response.json()
        except FileNotFoundError:
            print(f"Файл {csv_file} не найден")
            return None
        except Exception as e:
            print(f"Ошибка: {e}")
            return None

    def download_results(self, download_url):
        try:
            full_url = f"{self.base_url}{download_url}"
            response = requests.get(full_url, timeout=10)

            filename = f"predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            with open(filename, 'wb') as f:
                f.write(response.content)
            print(f"Результаты сохранены в {filename}")
            return filename
        except Exception as e:
            print(f"Ошибка скачивания: {e}")
            return None


class CommandLineClient:
    def __init__(self):
        self.client = ModelClient()
        self.check_service()

    def check_service(self):
        print("Проверка доступности сервиса...")
        health = self.client.health_check()

        if health:
            print(f"Сервис доступен")
            print(f"   Модель загружена: {'Да' if health.get('model_loaded') else 'Нет'}")
            print(f"   Время: {health.get('timestamp', 'N/A')}")
            return True
        else:
            print("Сервис недоступен")
            return False

    def show_model_info(self):
        """Показать информацию о модели"""
        info = self.client.get_model_info()

        if info and info.get('model_loaded'):
            print("\nИнформация о модели:")
            print(f"   Путь к модели: {info.get('model_path', 'N/A')}")
            print(f"   Классы: {', '.join(info.get('classes', []))}")
            print(f"   Количество признаков: {info.get('features_count', 0)}")
            if info.get('features'):
                print(f"   Признаки: {', '.join(info.get('features', []))}")
        elif info:
            print("Модель не загружена")
        return info

    def predict_from_csv(self, csv_file):
        """Предсказание из CSV файла"""
        print(f"Чтение CSV файла: {csv_file}")

        # Проверяем существование файла
        if not os.path.exists(csv_file):
            print(f"Файл {csv_file} не найден")

            # Показываем доступные CSV файлы
            csv_files = list(Path('.').glob('*.csv'))
            if csv_files:
                print("\nДоступные CSV файлы:")
                for file in csv_files:
                    print(f"  - {file.name}")
            return

        # Отправляем на обработку
        print("Отправка данных на сервер...")
        result = self.client.predict_batch_csv(csv_file)

        if result and result.get('success'):
            print(f"Обработано записей: {result.get('results_count', 0)}")

            # Скачиваем результаты если есть ссылка
            if 'download_url' in result:
                print("Скачивание результатов...")
                self.client.download_results(result['download_url'])
            else:
                # Сохраняем JSON результаты
                filename = f"results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
                with open(filename, 'w', encoding='utf-8') as f:
                    json.dump(result, f, indent=2, ensure_ascii=False)
                print(f"Результаты сохранены в {filename}")
        elif result:
            print(f"Ошибка: {result.get('error', 'Unknown error')}")




    def show_help(self):
        """Показать справку"""
        print("""
Команды:
  --csv FILE              Предсказание из CSV файла
  --predict TIMESTAMP VALUE  Одиночное предсказание
  --info                 Показать информацию о модели
  --health               Проверить доступность сервиса
  --help                 Показать эту справку

        """)

    def run(self):
        parser = argparse.ArgumentParser(
            description='Клиент для сервиса предсказания событий сенсора',
            add_help=False
        )

        parser.add_argument('--csv', type=str, help='CSV файл для предсказания')
        parser.add_argument('--predict', nargs=2, metavar=('TIMESTAMP', 'VALUE'),
                            help='Одиночное предсказание')
        parser.add_argument('--info', action='store_true', help='Показать информацию о модели')
        parser.add_argument('--health', action='store_true', help='Проверить сервис')
        parser.add_argument('--help', action='store_true', help='Показать справку')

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

        elif args.csv:
            self.predict_from_csv(args.csv)

        elif args.predict:
            timestamp, sensor_value = args.predict
            try:
                sensor_value = int(sensor_value)
                result = self.client.predict_single(timestamp, sensor_value)
                if result:
                    if result.get('success'):
                        print(f"   Событие: {result.get('predicted_class', 'N/A')}")
                        print(f"   Вероятность: {result.get('confidence', 0):.3f}")
                        print(f"   Время: {result.get('timestamp', 'N/A')}")
                        print(f"   Датчик: {result.get('sensor_value', 'N/A')}")
                    else:
                        print(f"   Ошибка: {result.get('error', 'Unknown error')}")
            except ValueError:
                print(f"Ошибка предсказания")

        else:
            print("Неизвестная команда")
            self.show_help()


def main():

    client = CommandLineClient()
    client.run()


if __name__ == "__main__":
    main()