def prepare_text(text):
    return " ".join(text.split())

text = input("دەق بنووسە: ")
print(prepare_text(text))
