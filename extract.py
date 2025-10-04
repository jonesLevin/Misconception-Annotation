import zipfile

def extract_data():
    with zipfile.ZipFile('./data/map-charting-student-math-misunderstandings.zip') as zipref:
        zipref.extractall('./data/')

