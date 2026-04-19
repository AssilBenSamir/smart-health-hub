from setuptools import find_packages, setup

setup(
    name='smart-health-ai',
    version='0.1.0',
    author='Ton Nom',
    description='Medical specialty prediction using BioBERT',
    packages=find_packages(),
    python_requires='>=3.11',
    install_requires=[
        'pandas',
        'numpy',
        'matplotlib',
        'seaborn',
        'scikit-learn',
        'torch',
        'transformers',
        'datasets',
        'flask',
        'requests',
        'mlflow',
    ]
)
