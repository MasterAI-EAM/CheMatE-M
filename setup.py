from setuptools import setup, find_packages

setup(
    name='chemate',
    version='0.1.0',
    package_dir={'': 'src'},
    packages=find_packages(where='src'),
    install_requires=[
        'pandas',
        'pyyaml',
        'numpy',
        'scikit-learn',
        'torch',
        'transformers',
        'datasets',
        'rdkit',
        'tqdm',
    ],
    python_requires='>=3.9',
    description='CheMatE: a ModernBERT chemistry encoder for SMILES + scientific text',
)
