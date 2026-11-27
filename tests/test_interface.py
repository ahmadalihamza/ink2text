from streamlit.testing.v1 import AppTest


def test_clear_recognition_resets_editor():
    app = AppTest.from_string(
        "from src.interface import recognition; recognition()", default_timeout=15
    ).run()
    app.text_area[0].set_value("An edited transcription").run()
    assert app.text_area[0].value == "An edited transcription"
    previous_key = app.text_area[0].key
    clear = next(button for button in app.button if button.label == "Clear workspace")
    clear.click().run()
    assert not app.exception
    assert app.text_area[0].value == ""
    assert app.text_area[0].key != previous_key
