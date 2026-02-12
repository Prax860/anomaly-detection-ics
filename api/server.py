from fastapi import FastAPI
app = FastAPI()

@app.get("/")
def test():
    return {"status": "running"}
def plot_errors(errors):
    pass
