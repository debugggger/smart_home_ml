
import numpy as np
from keras import models, layers
from tensorflow import keras

from config import Config



class SingleSensorClassifier:
    def __init__(self, input_shape, n_classes):
        self.input_shape = input_shape
        self.n_classes = n_classes
        self.model = None
        self.history = None

    def build_model(self):

        model = models.Sequential([
            # Входной слой
            layers.Input(shape=self.input_shape),

            # Первый скрытый слой
            layers.Dense(64, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(Config.DROPOUT_RATE),

            # Второй скрытый слой
            layers.Dense(32, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(Config.DROPOUT_RATE * 0.5),

            # Третий скрытый слой
            layers.Dense(16, activation='relu'),

            # Выходной слой
            layers.Dense(self.n_classes, activation='softmax')
        ])

        optimizer = keras.optimizers.Adam(
            learning_rate=Config.LEARNING_RATE
        )

        model.compile(
            optimizer=optimizer,
            loss='categorical_crossentropy',
            metrics=['accuracy',
                     keras.metrics.Precision(name='precision'),
                     keras.metrics.Recall(name='recall')]
        )

        self.model = model
        print("Модель создана")
        model.summary()

        return model

    def train(self, X_train, y_train_onehot, X_val, y_val_onehot):

        # Простые callback'и
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=15,
                restore_best_weights=True,
                verbose=1
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-6,
                verbose=1
            )
        ]

        self.history = self.model.fit(
            X_train, y_train_onehot,
            validation_data=(X_val, y_val_onehot) if len(X_val) > 0 else None,
            epochs=Config.EPOCHS,
            batch_size=Config.BATCH_SIZE,
            callbacks=callbacks,
            verbose=1,
            shuffle=True
        )

        print("Обучение завершено")

        return self.history

    def predict_single(self, features_scaled, label_encoder):

        if self.model is None:
            return None

        probabilities = self.model.predict(features_scaled, verbose=0)[0]
        prediction = np.argmax(probabilities)
        predicted_class = label_encoder.inverse_transform([prediction])[0]
        confidence = float(probabilities[prediction])
        top_n = min(3, len(probabilities))
        top_indices = probabilities.argsort()[-top_n:][::-1]

        top_classes = []
        for idx in top_indices:
            class_name = label_encoder.inverse_transform([idx])[0]
            top_classes.append({
                'class': class_name,
                'probability': float(probabilities[idx])
            })

        return {
            'predicted_class': predicted_class,
            'confidence': confidence,
            'top_classes': top_classes,
            'probabilities': probabilities
        }

    def save_model(self):
        if self.model is not None:
            self.model.save(Config.MODEL_FILE)
            print(f"Модель сохранена в {Config.MODEL_FILE}")
        else:
            print("Модель не обучена")

    def load_model(self):
        try:
            self.model = models.load_model(Config.MODEL_FILE)
            print(f"Модель загружена из {Config.MODEL_FILE}")
            return self.model
        except Exception as e:
            print(f"Ошибка загрузки модели: {e}")
            return None