"""
Utility functions and classes for data loading, preprocessing, and analysis in the context of spectroscopy PCA-SVM classification.

Author: Zheng Tang
Copyright (C) 2024 Zheng Tang, Swansea University.
<zheng.tang@swansea.ac.uk>
"""

import os
import sys
import warnings
import glob
import re
import numpy as np
import pandas as pd
import scipy.stats as stats
import matplotlib.pyplot as plt
from scipy import sparse
from scipy.sparse.linalg import spsolve
from sklearn import decomposition

from scipy.interpolate import interp1d
from scipy.linalg import cho_factor, cho_solve

from sklearn import svm
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from imblearn.over_sampling import SMOTE

from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


class TrainDataLoader:
    """
    A class for loading and preprocessing training data for spectroscopy PCA-SVM classification.

    Parameters:
    - data_path (str): The path to the training data CSV file.
    - lower bound (int): The lower bound of the wavenumber range to be included in the preprocessed data.
    - upper_bound (int): The upper bound of the wavenumber range to be included in the preprocessed data.
    """

    def __init__(self, data_path, lower_bound, upper_bound, scenario):
        """
        Initialize the TrainDataLoader object.
        """
        # Load the dataset, get all original spectra, labels, and patient numbers
        self.data_path = data_path

        # Read individual patient samples from the CSV file
        self.df_raw = process_csv(data_path, lower_bound, upper_bound, is_labeled=True)
        self.labels = self.df_raw["Label"]
        self.patient_numbers = self.df_raw["Patient"]

        # Shuffle the data by patient
        self.df_raw = shuffle_by_patient(self.df_raw)
        self.df_pre_alss = self.df_raw.drop(columns=["Label", "Patient", "file_name"])

        # Apply baseline correction
        print("Applying baseline correction (this may take a while)")
        self.df_pre_alss = self.df_pre_alss.astype(float)
        self.df_post_alss = baseline_correction(self.df_pre_alss)

        # Adjust labels according to classification scenario
        self.df_recomb = pd.concat(
            [self.patient_numbers, self.labels, self.df_post_alss], axis=1
        )
        self.X, self.groups, self.y = get_scenario_specs(scenario, self.df_recomb)
        self.new_column_names = np.arange(lower_bound, upper_bound + 1)
        self.X.columns = self.new_column_names

    def get_X(self):
        """
        Get the preprocessed training data.
        Returns:
        - X (pd.DataFrame): The preprocessed training data.
        """
        return self.X

    def get_y(self):
        """
        Get the labels for the training data.

        Returns:
        - y (pd.Series): The labels for the training data.
        """
        return self.y

    def get_patient_numbers(self):
        """
        Get the patient numbers associated with the training data.

        Returns:
        - groups (pd.Series): The patient numbers associated with the training data.
        """
        return self.groups_avc

    def get_original_data(self):
        """
        Get the original raw data.

        Returns:
        - df_raw (pd.DataFrame): The original raw data.
        """
        return self.df_raw

    def get_path(self):
        """
        Get the path to the training data CSV file.

        Returns:
        - data_path (str): The path to the training data CSV file.
        """
        return self.data_path


class TestDataLoader:
    """
    A class for loading and preprocessing test data for spectroscopy PCA-SVM classification.

    Parameters:
    - data_path (str): The path to the test data CSV file(s).
    """

    def __init__(self, data_path, lower_bound, upper_bound):
        """
        Initialize the TestDataLoader object.

        """
        # Load test data from csv files
        self.data_path = data_path
        self.df_raw = process_csv(data_path, lower_bound, upper_bound, is_labeled=False)
        if "file_name" in self.df_raw.columns:
            self.df_pre_alss = self.df_raw.drop(columns=["file_name"])
        if "Patient" in self.df_raw.columns:
            self.df_pre_alss = self.df_pre_alss.drop(columns=["Patient"])
        if "Label" in self.df_raw.columns:
            self.df_pre_alss = self.df_pre_alss.drop(columns=["Label"])

        # Apply baseline correction
        print("Applying baseline correction (this may take a while)")
        self.df_pre_alss = self.df_pre_alss.astype(float)
        self.df_post_alss = baseline_correction(self.df_pre_alss)

    def get_X(self):
        """
        Get the preprocessed test data.

        Returns:
        - df_post_alss (pd.DataFrame): The preprocessed test data.
        """
        return self.df_post_alss

    def get_original_data(self):
        """
        Get the original raw data (concatenated).

        Returns:
        - df_raw (pd.DataFrame): The original raw data.
        """
        return self.df_raw

    def get_path(self):
        """
        Get the path to the test data CSV file.

        Returns:
        - data_path (str): The path to the test data CSV file.
        """
        return self.data_path


def process_csv(
    data_path, lower_bound, upper_bound, is_labeled, shift=0, type="Blood"
) -> pd.DataFrame:
    """
    Process the CSV files in the given directory and return a DataFrame.

    Args:
    - data_path (str): The path to the directory containing the CSV files.
    - lower_bound (int): The lower bound of the wavenumber range to be included in the preprocessed data.
    - upper_bound (int): The upper bound of the wavenumber range to be included in the preprocessed data.

    Returns:
    - df_raw (pd.DataFrame): The processed DataFrame.
    """
    csv_files = glob.glob(data_path + "*.csv")
    print("Found", len(csv_files), "CSV files in the directory")
    if "Synthetic" in data_path:
        df_raw = pd.read_csv(csv_files[0])
        patient_IDs_synth = np.arange(0, len(df_raw))
        df_raw.insert(0, "Patient", patient_IDs_synth)
        df_raw.insert(0, "file_name", patient_IDs_synth)
    else:
        df_raw = pd.DataFrame()
        for file in csv_files:
            filename = os.path.basename(file)
            print("Processing:", filename)
            sample = pd.read_csv(file)

            if type == "Urine":
                # Remove first two rows of sample
                sample = sample.iloc[1:]

            # Filter rows where wavenumber column contains only whole wavenumbers (4000.00 etc)
            sample = sample[sample.iloc[:, 0].apply(lambda x: float(x).is_integer())]

            og_wavenumber_bounds = pd.DataFrame(
                sample.iloc[:, 0]
            )  # Extract the wavenumber bounds from the first column

            og_wavenumber_bounds = og_wavenumber_bounds.apply(
                pd.to_numeric, errors="coerce"
            )
            og_wavenumber_bounds = og_wavenumber_bounds.dropna(
                axis=0, how="any"
            ).astype(int)

            # print(og_wavenumber_bounds.T.min(axis=1))

            if og_wavenumber_bounds.T.min(axis=1).item() <= 1:
                print(f"shifting oral data by {shift}")
                og_wavenumber_bounds = og_wavenumber_bounds + shift

            sample = sample.T.dropna(how="all")
            sample = sample.drop(sample.index[0])  # Drop the wavenumber row
            sample = sample.apply(pd.to_numeric, errors="coerce")
            sample = sample.dropna(axis=1, how="any")
            sample = sample.reset_index(drop=True)

            # Rename columns to wavenumber values
            sample.columns = og_wavenumber_bounds.iloc[:, 0]

            if sample.isnull().values.any() or sample.isna().values.any():
                print("Warning: Sample contains missing values.")
            else:
                print("No missing values in the sample.")

            # Interpolate the data to fill in missing wavenumbers, default interval (step size) = 1
            sample = interpolate(sample.T, method="linear", interval=1).T

            # # Drop columns outside the specified bounds
            try:
                sample = sample[[int(i) for i in range(lower_bound, upper_bound + 1)]]
            except KeyError as e:
                print(
                    "Error: Please check the wavenumber bounds in configuration match the data"
                )
                sys.exit()

            # Add labels to the training data
            if is_labeled:
                if type == "Blood":
                    if "He" in filename:
                        sample = 100 - sample  # Invert the panc data
                        sample.insert(0, "Label", 0)  # pancreatic cohort healthy
                    elif "Pm" in filename:
                        sample = 100 - sample  # Invert the panc data
                        sample.insert(0, "Label", 1)  # pancreatic premalignant
                    elif "EC" in filename:
                        sample = 100 - sample  # Invert the panc data
                        sample.insert(0, "Label", 2)  # pancreatic early cancer
                    elif "Ca" in filename:
                        sample = 100 - sample  # Invert the panc data
                        sample.insert(0, "Label", 3)  # pancreatic advanced cancer
                    elif re.match(r"H\d+", filename) or re.match(r"HW\d+", filename):
                        sample.insert(0, "Label", 4)  # oral cohort healthy - non-smoker
                    elif re.match(r"T\d+", filename) or re.match(r"TW\d+", filename):
                        sample.insert(0, "Label", 5)  # oral cohort healthy - smoker
                    elif re.match(r"P\d+", filename) or re.match(r"PW\d+", filename):
                        sample.insert(0, "Label", 6)  # oral premalignant
                    elif re.match(r"C\d+", filename) or re.match(r"CW\d+", filename):
                        sample.insert(0, "Label", 7)  # oral cancer
                    else:
                        print("Label not found in filename, inserting pseudo label 999")
                        sample.insert(0, "Label", 999)
                elif type == "Urine":
                    if filename.split("_")[-1][0] == "0":
                        sample.insert(0, "Label", 0)  # non-cancer
                    elif filename.split("_")[-1][0] == "1":
                        sample.insert(0, "Label", 1)  # cancer
                    else:
                        print("Label not found in filename, inserting pseudo label 999")
                        sample.insert(0, "Label", 999)

            sample.insert(0, "file_name", filename)

            if is_labeled:
                print("Sample label:", sample.iloc[0, 1])

            # Add patient ID to the training data
            if type == "Blood":
                patient_ID = filename.split()[0]  # this is hardcoded for now
                if patient_ID is not None:
                    sample.insert(1, "Patient", patient_ID)
            elif type == "Urine":
                patient_ID = filename.split("_")[0]  # this is hardcoded for now
                if patient_ID is not None:
                    sample.insert(1, "Patient", patient_ID)
            else:
                print(
                    "Patient number not found in filename, inserting pseudo patient number 0"
                )
                sample.insert(1, "Patient", 0)

            df_raw = pd.concat([df_raw, sample], axis=0)

        # May want to make sure this is still needed
        if len(df_raw.columns) < len(
            df_raw
        ):  # If test data had already been formatted in CSV
            print("This is a pre-processed file")
            df_raw = df_raw.T
            df_raw = df_raw.drop(df_raw.index[-1])
            df_raw = df_raw.rename(columns={0: "Label"})
        if df_raw.empty:
            sys.exit("No sample found in the directory: " + data_path)

    return df_raw.reset_index(drop=True)


def interpolate(sample, method="linear", interval=1):
    sample = sample.reindex(
        np.arange(sample.index.min(), sample.index.max() + 1, interval)
    )  # Reindex the data to fill in any missing wavenumbers
    sample = sample.interpolate(method=method)
    return sample


# Read configuration from file
def read_config(config_name):
    __location__ = os.path.realpath(
        os.path.join(os.getcwd(), os.path.dirname(__file__))
    )
    configuration_path = os.path.join(__location__, config_name)
    configuration = {}
    with open(configuration_path, "r") as myfile:
        configuration_txt = myfile.read().splitlines()
        for line in configuration_txt:
            if "lower_bound" in line:
                configuration["lower_bound"] = int(line.split(":")[-1].replace(" ", ""))
            elif "upper_bound" in line:
                configuration["upper_bound"] = int(line.split(":")[-1].replace(" ", ""))
            elif "model_folder_name" in line:
                configuration["model_folder_name"] = line.split(":")[-1].replace(
                    " ", ""
                )
            elif "test_data_folder_name" in line:
                configuration["test_data_folder_name"] = line.split(":")[-1].replace(
                    " ", ""
                )
            elif "sample_type" in line:
                configuration["sample_type"] = line.split(":")[-1].replace(" ", "")
    print("Read configuration from file successfully")
    return configuration


# Get scenario specific data frames, groups and labels
def get_scenario_specs(scenario, _df):
    """
    Get scenario specific data frames, groups, and labels.

    Args:
    - scenario (str): The classification scenario.
    - _df (pd.DataFrame): The input DataFrame.

    Returns:
    - df (pd.DataFrame): The scenario specific data frame.
    - groups (pd.Series): The groups associated with the data frame.
    - labels (pd.DataFrame): The labels associated with the data frame.

    """
    print("Scenario:", scenario)  # pvc, hvc, eva, mul not implemented yet
    print("Original Shape:", _df.shape)
    df = _df.reset_index(drop=True)
    if scenario == "pvc":
        df = df[df["Label"] != 0]
    elif scenario == "hvc":
        df = df[df["Label"] != 1]
    elif scenario == "eva":
        df = df[df["Label"] > 1]
    df = df.reset_index(drop=True)
    groups = df["Patient"]
    labels = pd.DataFrame(df["Label"])
    """
    0 - panc healthy
    1 - panc premalignant
    2 - panc early cancer
    3 - panc advanced cancer
    4 - oral cohort healthy - non-smoker
    5 - oral cohort healthy - smoker
    6 - oral premalignant
    7 - oral cancer
    """
    match scenario:
        case "hva":  # healthy vs all non healthy (cancer and premalignant)
            labels["Label"] = np.where(
                labels["Label"].isin([0, 4, 5, 6]), 0, 1
            )  # TODO: non-smoker (4) vs smoker (5)
        case "hvc":  # healthy vs cancer
            labels["Label"] = np.where(
                labels["Label"].isin([0, 4, 5]), 0, 1
            )  # TODO:for now this is okay
        case "hvpvc":  # healthy vs premalignant vs cancer
            labels["Label"] = np.where(
                labels["Label"].isin([0, 4, 5]),
                0,
                np.where(labels["Label"].isin([1, 6]), 1, 2),
            )
        case "hvovp":
            labels["Label"] = np.where(
                labels["Label"].isin([0, 4, 5]),
                0,
                np.where(
                    labels["Label"].isin([7]),
                    1,
                    np.where(labels["Label"].isin([2, 3]), 2, 9),
                ),
            )  # healthy (0) vs oral cancer (1) vs pancreatic cancer (2)
        case "multi":
            labels["Label"] = np.where(
                labels["Label"].isin([0, 4, 5]), 0, labels["Label"]
            )  # healthy
            labels["Label"] = np.where(
                labels["Label"].isin([2, 3]), 3, labels["Label"]
            )  # combine pancreatic early and advanced cancer
        case "mega_multi":
            labels["Label"] = np.where(
                labels["Label"].isin([4, 5]), 4, labels["Label"]
            )  # just combine smoker and non-smoker
        case "abs_multi":
            pass

    df = df.drop(columns=["Patient", "Label"])
    return df, groups, labels


def shuffle_by_patient(df):
    """
    Shuffle the DataFrame by patient.

    Args:
    - df (pd.DataFrame): The input DataFrame.

    Returns:
    - shuffled_df (pd.DataFrame): The shuffled DataFrame.
    """
    # Get unique groups
    groups = df["Patient"].unique()
    # Shuffle the groups
    np.random.shuffle(groups)
    # Concatenate the shuffled groups
    shuffled_df = pd.concat(
        [df[df["Patient"] == group] for group in groups], ignore_index=True
    )
    return shuffled_df


def plot_mean_spectra(df, lower_bound=None, upper_bound=None):
    if "file_name" in df.columns:
        df = df.drop(columns=["file_name"])

    fig = plt.figure(figsize=(8, 6))
    if lower_bound is not None and upper_bound is not None:
        plt.xlim(lower_bound, upper_bound)

    for c in df["Label"].unique():
        mean_spectra = np.mean(
            df[df["Label"] == c]
            .drop(columns=["Patient", "Label"])
            .astype(float)
            .values,
            axis=0,
        )
        plt.plot(mean_spectra, label=f"Mean spectra for class {c}")
        plt.legend()


#        Asymmetric Least Square algorithm.
#        y       : signal
#        lam     : smoothness, often takes values between 10**2 and 10**9
#        p       : asymmetry value, often takes values between 0.001 and 0.1
#        niter   : number of iterations
#        z       : simulated (smoothed) signal
#        L       : length of y
#        D       : difference matrix
#        w       : weights
#        W       : diag(w)
def baseline_als(y, lam, p, niter=10):
    """
    Apply the Asymmetric Least Square algorithm for baseline correction.

    Args:
    - y (np.array): The input signal.
    - lam (float): smoothness, often takes values between 10**2 and 10**9
    - p (float): The asymmetry value, often takes values between 0.001 and 0.1
    - niter (int): The number of iterations.
    #        z       : simulated (smoothed) signal
    #        L       : length of y
    #        D       : difference matrix
    #        w       : weights
    #        W       : diag(w)

    Returns:
    - z (np.array): The baseline corrected signal.
    """
    L = len(y)
    D = sparse.csc_matrix(np.diff(np.eye(L), 2))
    w = np.ones(L)
    for i in range(niter):
        W = sparse.spdiags(w, 0, L, L)
        Z = W + lam * D.dot(D.transpose())
        z = spsolve(Z, w * y)
        w = p * (y > z) + (1 - p) * (y < z)
    return z


def optimized_asymmetric_least_squares(y, lambda_=1e5, p=0.01, max_iter=10, tol=1e-6):
    """
    Optimized Asymmetric Least Squares (O-ALS) for baseline estimation.

    Parameters:
        y: np.ndarray
            The measured spectrum (1D array).
        lambda_: float
            The smoothing factor.
        p: float
            Initial asymmetric penalty factor.
        max_iter: int
            Maximum number of iterations.
        tol: float
            Convergence tolerance.

    Returns:
        z: np.ndarray
            The estimated baseline.
    """
    m = len(y)
    D = np.zeros((m, m))
    for i in range(m - 2):
        D[i, i : i + 3] = [1, -2, 1]  # Construct second-order difference matrix

    W = np.ones(m)  # Initial weight vector

    for iteration in range(max_iter):
        W_diag = np.diag(W)  # Weight matrix as a diagonal matrix
        C = W_diag + lambda_ * (D.T @ D)  # Combine weight and smoothness constraints
        z = cho_solve(cho_factor(C), W_diag @ y)

        residuals = y - z
        new_W = np.where(residuals > 0, np.exp(-residuals), 0.998)

        # Check for convergence
        if np.linalg.norm(W - new_W) < tol:
            break
        W = new_W

    return z


def baseline_correction(df, alg="als", norm="mean", lam=50_000_000, p=0.001, niter=10):
    """
    Apply baseline correction to the input DataFrame.

    Args:
    - df (pd.DataFrame): The input DataFrame.

    Returns:
    - new_df (pd.DataFrame): The baseline corrected DataFrame.
    """
    print("Baseline correction method:", alg)
    df_arr = df.to_numpy()
    num_rows = df_arr.shape[0]
    num_cols = df_arr.shape[1]
    new_dt_arr = np.zeros((num_rows, num_cols))
    for i in range(num_rows):
        if alg == "als":
            data_point = df_arr[i] - baseline_als(df_arr[i], lam, p, niter)
        elif alg == "oals":
            data_point = df_arr[i] - optimized_asymmetric_least_squares(
                df_arr[i], lambda_=lam, p=p, max_iter=niter
            )
        if norm == "max":
            data_point = data_point / np.max(data_point)
        elif norm == "mean":
            data_point = (data_point - np.mean(data_point)) / (
                np.max(data_point) - np.min(data_point)
            )
        new_dt_arr[i, :] = data_point * 1
    new_df = pd.DataFrame(new_dt_arr)
    return new_df


def scale_data(X_train, X_test, X_val=pd.DataFrame(), mothod=None):
    if mothod == "standard":
        scaler = StandardScaler()
    elif mothod == "minmax":
        scaler = MinMaxScaler()
    elif mothod == None:
        return X_train.reset_index(drop=True), X_test.reset_index(drop=True)
    scaler.fit(X_train)
    X_train_scaled = scaler.transform(X_train)
    if not X_val.empty:
        X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    if not X_val.empty:
        return (
            pd.DataFrame(X_train_scaled),
            pd.DataFrame(X_val_scaled),
            pd.DataFrame(X_test_scaled),
        )
    else:
        return pd.DataFrame(X_train_scaled), pd.DataFrame(X_test_scaled)


def pca_determine_num(df, retain_percentage):
    """
    Determine the number of principal components to retain based on the explained variance.

    Args:
    - df (pd.DataFrame): The input DataFrame.
    - retain_percentage (float): The percentage of variance to retain.

    Returns:
    - num_components (int): The number of principal components to retain.
    """
    for i in range(1, 100):
        pca = decomposition.PCA(n_components=i, random_state=1)
        pca.fit(df)
        if sum(pca.explained_variance_ratio_[:i]) >= retain_percentage:
            return i
    return 100


def pca_whole(X_train, X_test, num_components, verbose=False):
    """
    Perform PCA on the whole dataset.

    Args:
    - X_train (pd.DataFrame): The training data.
    - X_test (pd.DataFrame): The test data.
    - num_components (int): The number of principal components to retain.
    - verbose (bool): Whether to print the percentage of variance explained.

    Returns:
    - X_train_redu (pd.DataFrame): The reduced training data.
    - X_test_redu (pd.DataFrame): The reduced test data.
    - pca (decomposition.PCA): The PCA object.
    """
    pca = decomposition.PCA(n_components=num_components, random_state=1)
    pca.fit(X_train)
    X_train_redu = pd.DataFrame(data=pca.transform(X_train))
    if X_test.empty == False:
        X_test_redu = pd.DataFrame(data=pca.transform(X_test))
    else:
        X_test_redu = pd.DataFrame()
    if verbose:
        print(
            "Percentage of variance explained: ",
            sum(pca.explained_variance_ratio_[:num_components]),
        )
    return X_train_redu, X_test_redu, pca


def pca_separated(X_train, X_test, y_train, num_components, verbose=False):
    """
    Perform PCA on data of different classes separately.

    Args:
    - X_train (pd.DataFrame): The training data.
    - X_test (pd.DataFrame): The test data.
    - y_train (pd.Series): The labels for the training data.
    - num_components (int): The number of principal components to retain.
    - verbose (bool): Whether to print the percentage of variance explained.

    Returns:
    - X_train_redu (pd.DataFrame): The reduced training data.
    - X_test_redu (pd.DataFrame): The reduced test data.
    - pca (decomposition.PCA): The PCA object.
    """
    classes = np.unique(y_train)
    num_classes = len(classes)
    recomb = pd.concat([X_train, y_train], axis=1)

    X_train_list = []
    X_test_list = []
    pca_list = []

    for c in classes:
        X_train_c = recomb[recomb["Label"] == c].drop(columns=["Label"])
        num_components = min(num_components, X_train_c.shape[0])
        # print("X_train_redu_c has nan: ", X_train_c.isna().any().any()) #####################################
        pca = decomposition.PCA(n_components=int(num_components), random_state=69)
        pca.fit(X_train_c)
        X_train_redu_c = pd.DataFrame(data=pca.transform(X_train))
        if X_test.empty == False:
            X_test_redu_c = pd.DataFrame(data=pca.transform(X_test))
        else:
            X_test_redu_c = pd.DataFrame()
        if verbose:
            print(
                "Percentage of class",
                c,
                "variance explained: ",
                sum(pca.explained_variance_ratio_[:num_components]),
            )
        X_train_list.append(X_train_redu_c)
        X_test_list.append(X_test_redu_c)
        pca_list.append(pca)

    X_train_redu = pd.concat(X_train_list, axis=1)
    X_test_redu = pd.concat(X_test_list, axis=1)

    return X_train_redu, X_test_redu, pca_list


def pca_show(df, num_components):

    pca = decomposition.PCA(n_components=num_components, random_state=1)
    pca.fit(df)

    plot_x = [n + 1 for n in range(num_components)]
    plot_y = [
        sum(pca.explained_variance_ratio_[: s + 1]) for s in range(num_components)
    ]
    plt.scatter(plot_x, plot_y)
    plt.ylabel("percentage of explained variance")
    plt.xlabel("principle components")
    plt.show


def generate_pca_loadings(X, num_components):
    """
    Generate the PCA loadings.

    Args:
    - pca (decomposition.PCA): The PCA object.
    - num_components (int): The number of principal components.
    - column_names (np.array): The column names.

    Returns:
    - loadings_df (pd.DataFrame): The PCA loadings.
    """
    pca = decomposition.PCA(n_components=int(num_components), random_state=1)
    pca.fit(X)
    loadings = pca.components_.T * np.sqrt(pca.explained_variance_)
    column_names = ["PC" + str(i) for i in range(1, num_components + 1)]
    loadings_df = pd.DataFrame(loadings, columns=column_names)
    return loadings_df, pca, pca.transform(X)


def run_cross_validation(
    model,
    model_hp,
    class_weight,
    kfold,
    num_pc,
    separate_pca,
    run_lda,
    run_smote,
    run_cycle_aug,
    scale,
    use_grad,
    df,
    labels,
    groups,
    verbose=False,
    show_cm=False,
):
    if kfold == 0:
        # print("Running leave-one-out cross-validation")
        logo = LeaveOneGroupOut()
        split = logo.split(df, labels, groups)
    else:
        print("Running Stratified k-fold cross-validation")
        sgkf = StratifiedGroupKFold(n_splits=kfold)
        split = sgkf.split(df, labels, groups)

    n_classes = np.unique(labels).shape[0]
    print("Number of classes: ", n_classes)
    acc_history = []
    f1_history = []
    sen_history = []
    spec_history = []
    fold_count = 1

    for train_index, test_index in split:
        if verbose:
            print("Fold", fold_count)
        X_train, X_test = df.iloc[train_index], df.iloc[test_index]
        y_train, y_test = labels.iloc[train_index], labels.iloc[test_index]
        groups_train, groups_test = groups.iloc[train_index], groups.iloc[test_index]

        if kfold == 0 and verbose:
            print(groups_test)

        if verbose:
            print("Training data shape:", X_train.shape)
            print("Test data shape:", X_test.shape)

        if run_smote:
            if verbose:
                print("Running SMOTE")
            smote = SMOTE(random_state=69)
            X_train, y_train = smote.fit_resample(X_train, y_train)

        if run_cycle_aug:
            pass

        X_train, X_test = scale_data(X_train, X_test, mothod=scale)
        y_train, y_test = y_train.reset_index(drop=True), y_test.reset_index(drop=True)

        if use_grad:
            X_train = pd.DataFrame(np.gradient(X_train, axis=1))
            X_test = pd.DataFrame(np.gradient(X_test, axis=1))
            y_train = y_train.reset_index(drop=True)

        if verbose:
            print("y_train unique values: ", np.unique(y_train, return_counts=True))
            print("y_test unique values", np.unique(y_test, return_counts=True))

        if num_pc != 0:
            if separate_pca:
                X_train, X_test, pca_list = pca_separated(
                    X_train, X_test, y_train, num_pc, verbose=verbose
                )
            else:
                X_train, X_test, pca = pca_whole(
                    X_train, X_test, num_pc, verbose=verbose
                )
        else:
            if verbose:
                print("Running without PCA")

        if verbose:
            print("Training data shape after pca:", X_train.shape)
            print("Test data shape after pca :", X_test.shape)

        if run_lda and model != "lda":
            lda = LDA()
            X_train = lda.fit_transform(X_train, y_train.to_numpy().ravel())
            if not X_test.empty:
                X_test = lda.transform(X_test)

        if model == "svm":
            if not model_hp:
                classifier = svm.SVC(class_weight=class_weight)
            else:
                classifier = svm.SVC(
                    C=model_hp[0],
                    gamma=model_hp[1],
                    kernel=model_hp[2],
                    class_weight=class_weight,
                )
        elif model == "lda":
            classifier = LDA()
        elif model == "rf":
            classifier = RandomForestClassifier()
        else:
            print("Model not supported")
            exit()

        classifier.fit(X_train, y_train.to_numpy().ravel())
        y_pred = classifier.predict(X_test)

        if show_cm:
            cm = confusion_matrix(y_test, y_pred)
            disp = ConfusionMatrixDisplay.from_predictions(
                y_test,
                y_pred,
                display_labels=np.unique(y_train),
                colorbar=False,
                cmap=plt.cm.Greys,
            )

        if kfold != 0 and n_classes == 2:
            tn, fp, fn, tp = confusion_matrix(y_true=y_test, y_pred=y_pred).ravel()
            sensitivity = tp / (tp + fn)
            specificity = tn / (tn + fp)
            if not (y_test == 0).any().any():
                if not (y_test == 5).any().any():
                    f1 = f1_score(y_true=y_test, y_pred=y_pred, pos_label=1)
                else:
                    f1 = f1_score(y_true=y_test, y_pred=y_pred, pos_label=5)
            else:
                f1 = f1_score(y_true=y_test, y_pred=y_pred)
            acc = balanced_accuracy_score(y_true=y_test, y_pred=y_pred)
            acc_history.append(acc)
            f1_history.append(f1)
            sen_history.append(sensitivity)
            spec_history.append(specificity)
        else:
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore", message="y_pred contains classes not in y_true"
                )
                acc, f1 = get_metrics(y_test, y_pred, n_classes)
                acc_history.append(acc)
                f1_history.append(f1)

        if verbose:
            print("Fold:", fold_count)
            print("Accuracy:", acc)
            print("F1 Score:", f1)

        fold_count += 1

    if verbose:
        print("Mean accuracy is ", np.mean(acc_history))
        print("Mean F1 score is ", np.mean(f1_history))
    if kfold == 0:  # LOOCV
        if n_classes == 2:
            return (
                np.mean(acc_history),
                np.mean(f1_history),
                np.mean(sen_history),
                np.mean(spec_history),
            )
        else:
            return np.mean(acc_history)
    else:  # k-fold cv
        if n_classes == 2:
            return (
                np.mean(acc_history),
                np.mean(f1_history),
                np.mean(sen_history),
                np.mean(spec_history),
            )
        else:
            return np.mean(acc_history), np.mean(f1_history)


def get_metrics(y_test, y_pred_, n_classes):
    """
    Get the accuracy, sensitivity, specificity, and F1 score.

    Args:
    - y_test (pd.Series): The true labels.
    - y_pred_ (np.array): The predicted labels.
    - n_classes (int): The number of classes.

    Returns:
    - acc (float): The accuracy.
    - sen (float): The sensitivity.
    - spec (float): The specificity.
    - f1 (float): The F1 score.
    """
    acc = balanced_accuracy_score(y_test, y_pred_)
    f1 = f1_score(y_test, y_pred_, average="macro")
    return acc, f1


def get_clopper_pearson(k, n, alpha=0.05):
    lower_bound = stats.beta.ppf(alpha / 2, k, n - k + 1)
    upper_bound = stats.beta.ppf(1 - alpha / 2, k + 1, n - k)
    return lower_bound, upper_bound
