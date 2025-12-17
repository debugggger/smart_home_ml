import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from config import Config
import warnings

warnings.filterwarnings('ignore')


class SingleSensorDataProcessor:
    def __init__(self):
        self.label_encoder = LabelEncoder()
        self.scaler = StandardScaler()
        self.feature_columns = None
        self.event_stats = {}

    def load_and_preprocess(self, file_path):
        try:
            df = pd.read_csv(file_path, encoding='utf-8')
            if df is None:
                print("Не удалось загрузить файл")
                return None

            df.columns = ['timestamp', 'event'] + list(df.columns[2:])
            df = df[['timestamp', 'event']]

            df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
            df = df.dropna(subset=['timestamp'])


            df = df.sort_values('timestamp')

            df['event'] = df['event'].astype(str).str.strip().str.lower()

            print(f"Загружено {len(df)} записей")

            events = df['event'].value_counts()
            print(f"Распределение событий:")
            for event, count in events.items():
                print(f"  {event}: {count} ({count / len(df) * 100:.1f}%)")

            return df

        except Exception as e:
            print(f"Ошибка загрузки: {e}")
            import traceback
            traceback.print_exc()
            return None

    def create_continuous_timeline(self, df):
        print("Создание непрерывного временного ряда")

        if df is None or len(df) == 0:
            return None

        start_time = df['timestamp'].min().floor('S')
        end_time = df['timestamp'].max().ceil('S')

        print(f"Начало: {start_time}")
        print(f"Конец: {end_time}")
        print(f"Длительность: {(end_time - start_time).total_seconds():.0f} секунд")

        timeline = pd.date_range(start=start_time, end=end_time, freq='1S')
        timeline_df = pd.DataFrame({'timestamp': timeline})

        print(f"Создано {len(timeline_df)} точек")

        df_events = df.copy()

        df_events['sensor_triggered'] = 1

        # Объединяем - все точки из timeline получат либо событие, либо no_event
        merged_df = pd.merge(
            timeline_df,
            df_events[['timestamp', 'event', 'sensor_triggered']],
            on='timestamp',
            how='left'  # LEFT JOIN - все точки из timeline остаются
        )

        merged_df['event'] = merged_df['event'].fillna('no_event')

        merged_df['sensor_triggered'] = merged_df['sensor_triggered'].fillna(0).astype(int)


        no_event_count = (merged_df['event'] == 'no_event').sum()
        event_count = len(merged_df) - no_event_count

        print(f"  Всего записей: {len(merged_df)}")
        print(f"  Событий (датчик=1): {event_count}")
        print(f"  No event (датчик=0): {no_event_count}")


        return merged_df

    def create_training_samples(self, df):
        print("Создание обучающих выборок")

        samples = []
        labels = []

        for i in range(len(df)):
            current_row = df.iloc[i]
            features = self._extract_basic_features(current_row)

            samples.append(features)
            labels.append(current_row['event'])

        print(f"Создано {len(samples)} обучающих выборок")
        return np.array(samples), np.array(labels)

    def _extract_basic_features(self, row):
        timestamp = row['timestamp']
        sensor_triggered = row['sensor_triggered']

        features = []

        features.append(sensor_triggered)

        # Временные признаки
        features.append(timestamp.hour)
        features.append(timestamp.minute)
        features.append(timestamp.second)

        # Циклические признаки времени
        features.append(np.sin(2 * np.pi * timestamp.hour / 24))
        features.append(np.cos(2 * np.pi * timestamp.hour / 24))
        features.append(np.sin(2 * np.pi * timestamp.minute / 60))
        features.append(np.cos(2 * np.pi * timestamp.minute / 60))

        # День недели
        features.append(timestamp.dayofweek)
        features.append(np.sin(2 * np.pi * timestamp.dayofweek / 7))
        features.append(np.cos(2 * np.pi * timestamp.dayofweek / 7))

        # Выходной день
        features.append(1 if timestamp.dayofweek >= 5 else 0)

        #  Часть дня
        hour = timestamp.hour
        features.append(1 if 0 <= hour < 6 else 0)  # Ночь
        features.append(1 if 6 <= hour < 12 else 0)  # Утро
        features.append(1 if 12 <= hour < 18 else 0)  # День
        features.append(1 if 18 <= hour < 24 else 0)  # Вечер

        features.append(timestamp.month)
        features.append(timestamp.day)
        features.append(timestamp.isocalendar().week)

        return np.array(features)

    def prepare_training_data(self, df):

        X, y = self.create_training_samples(df)

        self.label_encoder.fit(y)
        y_encoded = self.label_encoder.transform(y)

        print(f" Классы: {list(self.label_encoder.classes_)}")

        # # Статистика по классам
        # print(f"Распределение классов:")
        # unique, counts = np.unique(y, return_counts=True)
        # total = len(y)
        # for cls, count in zip(unique, counts):
        #     percentage = count / total * 100
        #     print(f"  {cls}: {count} ({percentage:.1f}%)")

        # Разделяем данные
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded,
            test_size=Config.TEST_SIZE,
            random_state=Config.RANDOM_STATE,
            stratify=y_encoded,
            shuffle=True
        )

        # Масштабируем признаки
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test) if len(X_test) > 0 else np.array([]).reshape(0, X.shape[1])

        n_classes = len(self.label_encoder.classes_)
        y_train_onehot = self._to_onehot(y_train, n_classes)
        y_test_onehot = self._to_onehot(y_test, n_classes) if len(y_test) > 0 else np.array([]).reshape(0, n_classes)

        self.feature_columns = [
            'sensor_triggered', 'hour', 'minute', 'second',
            'hour_sin', 'hour_cos', 'minute_sin', 'minute_cos',
            'day_of_week', 'day_sin', 'day_cos', 'is_weekend',
            'is_night', 'is_morning', 'is_afternoon', 'is_evening',
            'month', 'day', 'week_of_year'
        ]

        print(f"   X_train: {X_train_scaled.shape}")
        print(f"   y_train: {y_train.shape}")
        print(f"   X_test:  {X_test_scaled.shape}")
        print(f"   y_test:  {y_test.shape}")
        print(f"   Количество признаков: {X.shape[1]}")

        return (X_train_scaled, y_train, y_train_onehot,
                X_test_scaled, y_test, y_test_onehot,
                self.feature_columns, n_classes)

    def _to_onehot(self, y, n_classes):
        if len(y) == 0:
            return np.array([]).reshape(0, n_classes)
        y_onehot = np.zeros((len(y), n_classes))
        y_onehot[np.arange(len(y)), y] = 1
        return y_onehot

    def prepare_for_prediction(self, timestamp, sensor_value):
        dt = pd.to_datetime(timestamp)

        sensor_triggered = 1 if sensor_value > 0 else 0

        features = []

        features.append(sensor_triggered)

        features.append(dt.hour)
        features.append(dt.minute)
        features.append(dt.second)
        features.append(np.sin(2 * np.pi * dt.hour / 24))
        features.append(np.cos(2 * np.pi * dt.hour / 24))
        features.append(np.sin(2 * np.pi * dt.minute / 60))
        features.append(np.cos(2 * np.pi * dt.minute / 60))

        features.append(dt.dayofweek)
        features.append(np.sin(2 * np.pi * dt.dayofweek / 7))
        features.append(np.cos(2 * np.pi * dt.dayofweek / 7))

        features.append(1 if dt.dayofweek >= 5 else 0)

        hour = dt.hour
        features.append(1 if 0 <= hour < 6 else 0)
        features.append(1 if 6 <= hour < 12 else 0)
        features.append(1 if 12 <= hour < 18 else 0)
        features.append(1 if 18 <= hour < 24 else 0)

        features.append(dt.month)
        features.append(dt.day)
        features.append(dt.isocalendar().week)

        return np.array(features).reshape(1, -1)

    def save_preprocessors(self):
        joblib.dump(self.scaler, Config.SCALER_FILE)
        joblib.dump(self.label_encoder, Config.ENCODER_FILE)
        joblib.dump(self.feature_columns, Config.FEATURES_FILE)

    def load_preprocessors(self):
        self.scaler = joblib.load(Config.SCALER_FILE)
        self.label_encoder = joblib.load(Config.ENCODER_FILE)
        self.feature_columns = joblib.load(Config.FEATURES_FILE)