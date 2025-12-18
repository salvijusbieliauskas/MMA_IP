import os
import pickle
import warnings
import copy
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from process_data import (
    CONTINUOUS_FEATURES,
    MIN_TAG_FREQUENCY,
    compute_image_features_from_sources,
    encodeCategoricals,
    normalizeFeatureTag,
)

warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=pd.errors.PerformanceWarning)

BASE_DIR = Path(os.getcwd())
RANDOM_STATE = 5
MODEL_PATH = BASE_DIR / "trained_model.pkl"
TRAINING_FIGURES_DIR = BASE_DIR / "train_grafai"

MODEL_ARCHITECTURE = (512, 256, 128, 64)
MODEL_ALPHA = 0.003
MODEL_LEARNING_RATE = 0.0007
MODEL_BETA_1 = 0.85
MODEL_BETA_2 = 0.995

TRAIN_FILE = BASE_DIR / "processed_train.csv"
VAL_FILE = BASE_DIR / "processed_val.csv"
TEST_FILE = BASE_DIR / "processed_test.csv"

_CACHED_MODEL = None
_CACHED_PREPROCESSOR = None
_PRICE_MIN = None
_PRICE_MAX = None
TARGET_TRANSFORM = "sqrt"
PRICE_CLIP_MULTIPLIER = 1.2


def transform_price(values):
    if TARGET_TRANSFORM == "log":
        return np.log1p(values)
    return np.sqrt(values)


def inverse_transform_price(values):
    # REMOVE all clipping that uses training data statistics
    if TARGET_TRANSFORM == "log":
        predictions = np.expm1(values)
    else:
        values = np.maximum(values, 0)
        predictions = values ** 2
    
    predictions = np.maximum(predictions, 0)
    # REMOVED: No clipping based on training data
    return predictions


def get_transform_name() -> str:
    return "log1p" if TARGET_TRANSFORM == "log" else "square root"


def get_transform_short_name() -> str:
    return "log" if TARGET_TRANSFORM == "log" else "sqrt"


def ensure_training_figures_dir():
    TRAINING_FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    print("Loading preprocessed data...")

    train_df = pd.read_csv(TRAIN_FILE)
    val_df = pd.read_csv(VAL_FILE)
    test_df = pd.read_csv(TEST_FILE)

    print(f"Train set size: {len(train_df)}")
    print(f"Validation set size: {len(val_df)}")
    print(f"Test set size: {len(test_df)}")
    print(f"Total features: {len(train_df.columns) - 1}")

    return train_df, val_df, test_df


def prepare_features_and_target(train_df, val_df, test_df):
    print("\nPreparing features and target variable...")

    exclude_cols = ['property_type_raw', 'property_type', 'price_eur']

    feature_cols = [col for col in train_df.columns if col not in exclude_cols]

    print(f"Number of features: {len(feature_cols)}")

    X_train = train_df[feature_cols].values
    y_train = train_df['price_eur'].values

    X_val = val_df[feature_cols].values
    y_val = val_df['price_eur'].values

    X_test = test_df[feature_cols].values
    y_test = test_df['price_eur'].values

    print(f"\nApplying {get_transform_name()} transformation to prices...")
    y_train_transformed = transform_price(y_train)
    y_val_transformed = transform_price(y_val)
    y_test_transformed = transform_price(y_test)

    print(f"Training features shape: {X_train.shape}")
    print(f"Training target shape: {y_train.shape}")
    print(f"Target price range (training only): €{y_train.min():,.0f} - €{y_train.max():,.0f}")

    # IMPORTANT: Avoid data leakage — set global price min/max using training targets only.
    global _PRICE_MIN, _PRICE_MAX
    _PRICE_MIN = float(np.min(y_train)) if y_train.size else None
    _PRICE_MAX = float(np.max(y_train)) if y_train.size else None

    return X_train, y_train_transformed, X_val, y_val_transformed, X_test, y_test_transformed, feature_cols, (y_train, y_val, y_test)

def create_model():
    print("\nCreating neural network model...")
    arch_desc = " -> ".join(str(layer) for layer in MODEL_ARCHITECTURE)
    print(f"Architecture: Input -> {arch_desc} -> Output")
    print("Activation: ReLU")
    print("Optimizer: Adam")
    print("Manual early stopping with external validation set")
    print(f"Regularization: L2 with alpha={MODEL_ALPHA}")

    model = MLPRegressor(
        hidden_layer_sizes=MODEL_ARCHITECTURE,
        activation='relu',
        solver='adam',
        alpha=MODEL_ALPHA,
        batch_size='auto',
        learning_rate='adaptive',
        learning_rate_init=MODEL_LEARNING_RATE,
        max_iter=1,
        shuffle=True,
        random_state=RANDOM_STATE,
        early_stopping=False,
        beta_1=MODEL_BETA_1,
        beta_2=MODEL_BETA_2,
        epsilon=1e-08,
        warm_start=True,
        verbose=False
    )

    return model


def train_model(model, X_train, y_train, y_train_actual, X_val, y_val, y_val_actual):
    print("\nTraining the model with manual early stopping...")
    print("This may take a few minutes...")
    print("-" * 60)

    max_epochs = 1000
    patience = 30
    tol = 1e-4
    best_val_score = -np.inf
    best_model_state = None
    best_epoch = 0
    epochs_without_improvement = 0
    training_history = []

    for epoch in range(max_epochs):
        model.fit(X_train, y_train)

        val_score = model.score(X_val, y_val)
        train_loss = model.loss_

        train_predictions_actual = inverse_transform_price(model.predict(X_train))
        val_predictions_actual = inverse_transform_price(model.predict(X_val))
        train_mae = mean_absolute_error(y_train_actual, train_predictions_actual)
        val_mae = mean_absolute_error(y_val_actual, val_predictions_actual)

        training_history.append({
            'epoch': epoch + 1,
            'train_mae': float(train_mae),
            'val_mae': float(val_mae),
            'loss': float(train_loss),
            'val_score': float(val_score)
        })

        if epoch % 10 == 0 or epoch < 10:
            print(
                f"Epoch {epoch + 1}, loss = {train_loss:.8f}, val_score = {val_score:.6f}, "
                f"train_MAE = €{train_mae:,.2f}, val_MAE = €{val_mae:,.2f}"
            )

        if val_score > best_val_score + tol:
            best_val_score = val_score
            best_model_state = copy.deepcopy(model)
            best_epoch = epoch + 1
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            print(f"Early stopping triggered at epoch {epoch + 1}")
            break

    total_epochs = epoch + 1 if 'epoch' in locals() else 0

    if best_model_state is not None:
        model = best_model_state

    print("-" * 60)
    print("Training completed!")
    print(f"Number of epochs run: {total_epochs}")
    if best_epoch:
        print(f"Best epoch: {best_epoch}")
    print(f"Final loss: {model.loss_:.4f}")
    print(f"Best validation score: {best_val_score:.6f}")

    return model, (best_epoch or total_epochs), training_history


def evaluate_model(model, X, y_transformed, y_actual, dataset_name="Dataset"):
    predictions_transformed = model.predict(X)
    predictions = inverse_transform_price(predictions_transformed)

    mae = mean_absolute_error(y_actual, predictions)
    rmse = np.sqrt(mean_squared_error(y_actual, predictions))

    mae_transformed = mean_absolute_error(y_transformed, predictions_transformed)
    rmse_transformed = np.sqrt(mean_squared_error(y_transformed, predictions_transformed))

    print(f"\n{dataset_name} Results:")
    print(f"  MAE (actual):  €{mae:,.2f}")
    print(f"  RMSE (actual): €{rmse:,.2f}")
    transform_label = get_transform_short_name()
    print(f"  MAE ({transform_label}):     {mae_transformed:.4f}")
    print(f"  RMSE ({transform_label}):    {rmse_transformed:.4f}")

    return mae, rmse, predictions


def generate_training_plots(history):
    if not history:
        return

    ensure_training_figures_dir()
    history_df = pd.DataFrame(history)
    epochs = history_df['epoch']

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history_df['train_mae'], label='Train MAE', marker='o')
    plt.plot(epochs, history_df['val_mae'], label='Validation MAE', marker='o')
    plt.xlabel('Epoch')
    plt.ylabel('MAE (€)')
    plt.title('Training vs Validation MAE')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.3)
    mae_plot_path = TRAINING_FIGURES_DIR / 'training_mae.png'
    plt.tight_layout()
    plt.savefig(mae_plot_path, dpi=300)
    plt.close()

    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax1.plot(epochs, history_df['loss'], color='tab:purple', label='Training MSE')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Training MSE', color='tab:purple')
    ax1.tick_params(axis='y', labelcolor='tab:purple')
    ax1.grid(True, linestyle='--', alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(epochs, history_df['val_score'], color='tab:orange', label='Validation R²')
    ax2.set_ylabel('Validation R²', color='tab:orange')
    ax2.tick_params(axis='y', labelcolor='tab:orange')

    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, loc='center right')
    plt.title('Training MSE and Validation R² by Epoch')
    loss_plot_path = TRAINING_FIGURES_DIR / 'training_loss_val_score.png'
    fig.tight_layout()
    fig.savefig(loss_plot_path, dpi=300)
    plt.close(fig)

    print(f"Saved training plots to {mae_plot_path} and {loss_plot_path}")


def save_model(model, feature_cols):
    print(f"\nSaving model to {MODEL_PATH}...")

    model_data = {
        'model': model,
        'feature_columns': feature_cols,
        'random_state': RANDOM_STATE,
        # REMOVED: 'price_min' and 'price_max' - no longer needed
    }

    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(model_data, f)
    
    print("Model saved successfully!")

def load_model_from_disk():
    # REMOVED: global _PRICE_MIN, _PRICE_MAX
    if not MODEL_PATH.exists():
        return None
    with open(MODEL_PATH, 'rb') as f:
        model_data = pickle.load(f)
    # REMOVED: _PRICE_MIN = model_data.get('price_min', _PRICE_MIN)
    # REMOVED: _PRICE_MAX = model_data.get('price_max', _PRICE_MAX)
    return model_data

def load_model_from_disk():
    global _PRICE_MIN, _PRICE_MAX
    if not MODEL_PATH.exists():
        return None
    with open(MODEL_PATH, 'rb') as f:
        model_data = pickle.load(f)
    _PRICE_MIN = model_data.get('price_min', _PRICE_MIN)
    _PRICE_MAX = model_data.get('price_max', _PRICE_MAX)
    return model_data


def build_preprocessor():
    from collections import Counter

    ui_train_df = pd.read_csv(BASE_DIR / "uiReadytrain.csv")
    processed_train_df = pd.read_csv(BASE_DIR / "processed_train.csv")

    exclude_cols = ['property_type_raw', 'property_type', 'price_eur']
    expected_feature_cols = [col for col in processed_train_df.columns if col not in exclude_cols]

    tag_counter = Counter()
    for raw_features in ui_train_df["feature_list"].fillna(""):
        for raw_tag in raw_features.split("|"):
            normalized = normalizeFeatureTag(raw_tag)
            if normalized:
                tag_counter.update([normalized])

    selected_tags = sorted([tag for tag, count in tag_counter.items() if count >= MIN_TAG_FREQUENCY])
    tag_feature_cols = [f"has_{tag}" for tag in selected_tags] + ["has_other_feature"]

    numeric_cols = [col for col in CONTINUOUS_FEATURES if col in ui_train_df.columns]
    binary_cols_raw = ["has_pool", "has_sea_view", "has_garage", "has_close_to_town", "has_outdoor_surface"] + tag_feature_cols
    binary_cols = list(dict.fromkeys(binary_cols_raw))
    categorical_cols = ["location", "property_type"]

    category_levels = {col: sorted(ui_train_df[col].dropna().unique().tolist()) for col in categorical_cols}

    numeric_imputer = SimpleImputer(strategy="median")
    numeric_imputer.fit(ui_train_df[numeric_cols])

    scaler = StandardScaler()
    scaler.fit(numeric_imputer.transform(ui_train_df[numeric_cols]))

    return {
        'numeric_cols': numeric_cols,
        'binary_cols': binary_cols,
        'categorical_cols': categorical_cols,
        'category_levels': category_levels,
        'numeric_imputer': numeric_imputer,
        'scaler': scaler,
        'selected_tags': selected_tags,
        'tag_feature_cols': tag_feature_cols,
        'expected_feature_cols': expected_feature_cols
    }


def _normalize_image_folder_input(folder_value):
    if folder_value is None or isinstance(folder_value, (list, tuple, set, dict)):
        return None
    try:
        if pd.isna(folder_value):
            return None
    except Exception:
        pass
    folder_str = str(folder_value).strip()
    if not folder_str:
        return None
    return Path(folder_str)


def _normalize_image_paths_input(paths_value):
    if paths_value is None:
        return []
    if isinstance(paths_value, np.ndarray):
        iterable = paths_value.tolist()
    elif isinstance(paths_value, (list, tuple, set)):
        iterable = list(paths_value)
    else:
        iterable = [paths_value]

    normalized = []
    for item in iterable:
        if item is None:
            continue
        if isinstance(item, np.ndarray):
            normalized.extend(_normalize_image_paths_input(item.tolist()))
            continue
        if isinstance(item, (list, tuple, set)):
            normalized.extend(_normalize_image_paths_input(item))
            continue
        try:
            if pd.isna(item):
                continue
        except Exception:
            pass
        text = str(item).strip()
        if not text:
            continue
        parts = [text] if "|" not in text else [part.strip() for part in text.split("|") if part.strip()]
        for part in parts:
            normalized.append(Path(part))
    return normalized


def _normalize_image_inputs(folder_value, paths_value):
    folder_path = _normalize_image_folder_input(folder_value)
    explicit_paths = _normalize_image_paths_input(paths_value)
    has_reference = folder_path is not None or bool(explicit_paths)
    return folder_path, explicit_paths, has_reference


def _apply_image_features(df, default_image_folder=None, default_image_paths=None):
    default_folder_path, default_explicit_paths, default_has_reference = _normalize_image_inputs(
        default_image_folder, default_image_paths
    )
    columns_present = any(col in df.columns for col in ("image_folder", "image_paths"))
    if not columns_present and not default_has_reference:
        return df

    for idx, row in df.iterrows():
        row_folder = row['image_folder'] if 'image_folder' in df.columns else None
        row_paths = row['image_paths'] if 'image_paths' in df.columns else None

        folder_path, explicit_paths, has_reference = _normalize_image_inputs(row_folder, row_paths)
        if not has_reference:
            folder_path, explicit_paths, has_reference = default_folder_path, default_explicit_paths, default_has_reference

        if not has_reference:
            continue

        features = compute_image_features_from_sources(folder_path=folder_path, explicit_paths=explicit_paths)
        for key, value in features.items():
            df.at[idx, key] = value

    df.drop(columns=['image_folder', 'image_paths'], inplace=True, errors='ignore')
    return df


def preprocess_input(input_data, preprocessor, image_folder=None, image_paths=None):
    if isinstance(input_data, dict):
        df = pd.DataFrame([input_data])
    elif isinstance(input_data, pd.DataFrame):
        df = input_data.copy()
    else:
        raise ValueError("Input must be a dictionary or pandas DataFrame")

    required_cols = ['location', 'property_type', 'bedrooms', 'bathrooms', 'indoor_surface_sqm']
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    df['outdoor_surface_sqm'] = df.get('outdoor_surface_sqm', np.nan)
    df['total_surface'] = df['indoor_surface_sqm'] + df['outdoor_surface_sqm'].fillna(0)
    df['has_outdoor_surface'] = df['outdoor_surface_sqm'].notna().astype(int)
    df['feature_count'] = df.get('feature_list', '').apply(lambda x: 0 if pd.isna(x) or x == '' else len(str(x).split('|')))

    df = _apply_image_features(df, image_folder, image_paths)

    for col in ['description_length', 'number_of_images', 'average_brightness', 'average_contrast', 'avg_red', 'avg_green', 'avg_blue']:
        if col not in df.columns:
            df[col] = np.nan

    for feature_name in ["has_pool", "has_sea_view", "has_garage", "has_close_to_town"]:
        if feature_name not in df.columns:
            df[feature_name] = 0

    selected_tags_set = set(preprocessor['selected_tags'])

    tag_cols_dict = {}
    for tag in preprocessor['selected_tags']:
        col_name = f"has_{tag}"
        if col_name not in df.columns:
            tag_cols_dict[col_name] = 0
    if "has_other_feature" not in df.columns:
        tag_cols_dict["has_other_feature"] = 0

    tag_df = pd.DataFrame([tag_cols_dict] * len(df), index=df.index)

    for idx, row in df.iterrows():
        feature_list = row.get('feature_list', '')
        if pd.notna(feature_list) and feature_list:
            tags = set()
            for raw_tag in str(feature_list).split('|'):
                normalized = normalizeFeatureTag(raw_tag)
                if normalized:
                    tags.add(normalized)

            for tag in tags:
                col_name = f"has_{tag}"
                if tag in selected_tags_set and col_name in tag_df.columns:
                    tag_df.at[idx, col_name] = 1

            if any(tag not in selected_tags_set for tag in tags) and "has_other_feature" in tag_df.columns:
                tag_df.at[idx, "has_other_feature"] = 1

    new_cols = {}
    for col in tag_df.columns:
        if col not in df.columns:
            new_cols[col] = 0

    if new_cols:
        new_cols_df = pd.DataFrame([new_cols] * len(df), index=df.index)
        df = pd.concat([df, new_cols_df], axis=1)

    for col in tag_df.columns:
        if col in df.columns:
            df[col] = tag_df[col]

    numeric_cols = preprocessor['numeric_cols']
    df[numeric_cols] = preprocessor['numeric_imputer'].transform(df[numeric_cols])
    df[numeric_cols] = preprocessor['scaler'].transform(df[numeric_cols])

    encoded_df = encodeCategoricals(df, preprocessor['categorical_cols'], preprocessor['category_levels'])

    final_df = pd.concat([
        df[numeric_cols],
        df[preprocessor['binary_cols']],
        encoded_df
    ], axis=1)

    expected_cols = preprocessor['expected_feature_cols']
    for col in expected_cols:
        if col not in final_df.columns:
            final_df[col] = 0

    final_df = final_df[expected_cols]

    return final_df


def predict(input_data, image_folder=None, image_paths=None):
    global _CACHED_MODEL, _CACHED_PREPROCESSOR

    if _CACHED_MODEL is None:
        print("Loading model...")
        model_data = load_model_from_disk()

        if model_data is None:
            print("No trained model found. Training new model...")
            main()
            model_data = load_model_from_disk()
            if model_data is None:
                raise RuntimeError("Failed to train and load model")

        _CACHED_MODEL = model_data['model']
        print("Model loaded successfully!")

    if _CACHED_PREPROCESSOR is None:
        print("Building preprocessor...")
        _CACHED_PREPROCESSOR = build_preprocessor()
        print("Preprocessor built successfully!")

    processed_data = preprocess_input(input_data, _CACHED_PREPROCESSOR, image_folder=image_folder, image_paths=image_paths)

    predictions_transformed = _CACHED_MODEL.predict(processed_data.values)
    predictions = inverse_transform_price(predictions_transformed)

    return predictions


def main():
    print("=" * 60)
    print("NEURAL NETWORK TRAINING PIPELINE")
    print("=" * 60)

    train_df, val_df, test_df = load_data()

    X_train, y_train_transformed, X_val, y_val_transformed, X_test, y_test_transformed, feature_cols, (y_train, y_val, y_test) = prepare_features_and_target(
        train_df, val_df, test_df
    )

    model = create_model()

    model, best_epoch, training_history = train_model(
        model=model,
        X_train=X_train,
        y_train=y_train_transformed,    # Use transformed targets for training
        y_train_actual=y_train,         # Original targets for MAE calculation
        X_val=X_val,
        y_val=y_val_transformed,        # Use transformed targets for validation scoring
        y_val_actual=y_val,             # Original targets for MAE calculation
    )   

    generate_training_plots(training_history)

    print("\n" + "=" * 60)
    print("MODEL EVALUATION")
    print("=" * 60)

    train_mae, train_rmse, _ = evaluate_model(model, X_train, y_train_transformed, y_train, "Training Set")
    val_mae, val_rmse, _ = evaluate_model(model, X_val, y_val_transformed, y_val, "Validation Set")
    test_mae, test_rmse, _ = evaluate_model(model, X_test, y_test_transformed, y_test, "Test Set")

    save_model(model, feature_cols)

    print("\n" + "=" * 60)
    print("TRAINING SUMMARY")
    print("=" * 60)
    print(f"Model architecture: {model.hidden_layer_sizes}")
    print(f"Total parameters: ~{sum(model.coefs_[i].size for i in range(len(model.coefs_))):,}")
    print(f"Best epoch: {best_epoch}")
    print(f"\nFinal Results:")
    print(f"  Validation MAE:  €{val_mae:,.2f}")
    print(f"  Validation RMSE: €{val_rmse:,.2f}")
    print(f"  Test MAE:        €{test_mae:,.2f}")
    print(f"  Test RMSE:       €{test_rmse:,.2f}")
    print("=" * 60)
    print("\nTraining complete! Model saved as 'trained_model.pkl'")


if __name__ == "__main__":
    main()

