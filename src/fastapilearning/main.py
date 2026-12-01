
from turtle import title

from fastapi import FastAPI, Path

app = FastAPI(title="FastApiLearning")


@app.get("/")
async def read_root():
    return {"message": "Hello FastAPI"}


@app.get("/items/{item_id}")
async def read_item(item_id: int, q: str | None = None):
    return {"item_id": item_id, "q": q}

@app.get("/name/{name}")
async def hello_name(name: str):
    return {"message": f"Hello FastAPI {name}" }

@app.get(path="/book/{book_id}")
async def get_book(book_id: int=Path(..., gt=0,le=101)):
    return {"book_id": book_id, "title": f"这是第{book_id}本书"}
