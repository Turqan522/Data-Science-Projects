"""Small Azerbaijani sentiment baseline with handwritten examples."""
import sys
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

positive = ['çox yaxşı xidmət', 'məhsul əladır', 'çox razı qaldım', 'çox bəyəndim',
            'sürətli çatdırılma', 'keyfiyyət əladır', 'gözəl təcrübə', 'tövsiyə edirəm']
negative = ['çox pis xidmət', 'məhsul bərbaddır', 'narazı qaldım', 'heç bəyənmədim',
            'çatdırılma gecikdi', 'keyfiyyət pisdir', 'dəhşətli təcrübə', 'tövsiyə etmirəm']


def normalize(text):
    return text.translate(str.maketrans('İI', 'iı')).lower()


model = make_pipeline(TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5),
                                     preprocessor=normalize),
                      LogisticRegression(C=5))
model.fit(positive + negative, ['müsbət'] * len(positive) + ['mənfi'] * len(negative))


def classify(text):
    if model[0].transform([text]).nnz == 0:
        return 'naməlum'
    return model.predict([text])[0]


if __name__ == '__main__':
    for text in sys.argv[1:] or ['Xidmət əladır', 'Sifariş gecikdi', '123']:
        print(text, '→', classify(text))
