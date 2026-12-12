from pathlib import Path
from streamlit.testing.v1 import AppTest


def test_query_and_model_controls():
    a=AppTest.from_file(Path(__file__).resolve().parents[1]/'app.py',default_timeout=30).run()
    assert not a.exception and a.dataframe[0].value.shape==(3,2)
    a.slider[0].set_value(-1.7).run()
    a.slider[1].set_value(1.7).run()
    a.selectbox[0].set_value('RBF SVC').run()
    assert not a.exception and a.dataframe[1].value.shape==(3,5)
    assert list(a.dataframe[0].value.model)==['Linear logistic','Fourier logistic','RBF SVC']
