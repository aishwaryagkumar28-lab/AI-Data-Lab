import pandas as pd

def load_data(path):
    return pd.read_csv(path)


def preprocess(df):

    df = df.drop_duplicates()

    for col in df.columns:

        try:

            converted = pd.to_numeric(
                df[col],
                errors="coerce"
            )

            if converted.notna().sum() > len(df) * 0.7:

                df[col] = converted

                df[col] = df[col].fillna(
                    df[col].median()
                )

            else:

                mode = df[col].mode()

                if not mode.empty:

                    df[col] = df[col].fillna(
                        mode[0]
                    )

        except Exception:

            pass

    return df


def dataset_profile(df):

    return {

        "rows": len(df),

        "columns": len(df.columns),

        "column_names": list(df.columns),

        "numeric_columns":
            list(df.select_dtypes(include='number').columns),

        "categorical_columns":
            list(df.select_dtypes(exclude='number').columns),

        "missing_values":
            int(df.isnull().sum().sum())
    }