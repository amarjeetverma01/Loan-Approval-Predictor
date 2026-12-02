import streamlit as st
import pandas as pd


# Page Title
st.title("Student Placement Data Cleaning")

# Load Data
student_data = pd.read_csv("student_placement_data.csv")

# Show Original Data
st.subheader("Original Dataset")
st.dataframe(student_data.head())

# Fill Missing Values

student_data['CGPA'] = student_data['CGPA'].fillna(
    student_data['CGPA'].mean())

student_data['Internships'] = student_data['Internships'].fillna(
    student_data['Internships'].mean())

student_data['Aptitude_Score'] = student_data['Aptitude_Score'].fillna(
    student_data['Aptitude_Score'].mean())

student_data['Communication_Score'] = student_data['Communication_Score'].fillna(
    student_data['Communication_Score'].mean())

student_data['Backlogs'] = student_data['Backlogs'].fillna(
    student_data['Backlogs'].mean())

student_data['Training_Hours'] = student_data['Training_Hours'].fillna(
    student_data['Training_Hours'].mean())

student_data['Projects'] = student_data['Projects'].fillna(
    student_data['Projects'].mean())

student_data['Gender'] = student_data['Gender'].fillna(
    student_data['Gender'].mode()[0])

student_data['Degree'] = student_data['Degree'].fillna(
    student_data['Degree'].mode()[0])

student_data['Branch'] = student_data['Branch'].fillna(
    student_data['Branch'].mode()[0])

# Display Mean CGPA
st.subheader("Mean CGPA")
st.write(student_data['CGPA'].mean())

# Missing Values Count
st.subheader("Missing Values After Cleaning")
st.write(student_data.isna().sum())

# Cleaned Dataset
st.subheader("Cleaned Dataset")
st.dataframe(student_data.head())
