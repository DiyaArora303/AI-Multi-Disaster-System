import sys 
sys.path.insert(0, '.') 
from backend.database.db import engine, Base 
from backend.database import models 
Base.metadata.drop_all(bind=engine) 
Base.metadata.create_all(bind=engine) 
print('Tables created successfully!') 
