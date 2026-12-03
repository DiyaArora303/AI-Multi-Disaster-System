import pandas as pd,numpy as np,os,pickle
from sklearn.preprocessing import MinMaxScaler
os.environ['TF_CPP_MIN_LOG_LEVEL']='2'
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM,Dense,Dropout
from tensorflow.keras.callbacks import EarlyStopping,ReduceLROnPlateau
processed_file=r"C:\Users\Lenovo\Desktop\Work\Coding\AI-Multi-Disaster-System\data_pipeline\processed\cyclones.csv"
model_path=r"C:\Users\Lenovo\Desktop\Work\Coding\AI-Multi-Disaster-System\backend\models\cyclone\cyclone_model.h5"
scaler_path=r"C:\Users\Lenovo\Desktop\Work\Coding\AI-Multi-Disaster-System\backend\models\cyclone\cyclone_scaler.pkl"
os.makedirs(os.path.dirname(model_path),exist_ok=True)
SEQ_LEN=3;BATCH_SIZE=128;EPOCHS=100
df=pd.read_csv(processed_file,low_memory=False)
df['LAT']=pd.to_numeric(df['LAT'],errors='coerce')
df['LON']=pd.to_numeric(df['LON'],errors='coerce')
df=df.dropna(subset=['LAT','LON','ISO_TIME','NAME'])
df['LON']=df['LON'].apply(lambda x:x-360 if x>180 else x)
df=df[(df['LAT']>=-90)&(df['LAT']<=90)&(df['LON']>=-180)&(df['LON']<=180)]
df['ISO_TIME']=pd.to_datetime(df['ISO_TIME'],errors='coerce')
df=df.dropna(subset=['ISO_TIME'])
df['STORM_ID']=df['NAME'].astype(str)+'_'+df['ISO_TIME'].dt.year.astype(str)
df=df.sort_values(['STORM_ID','ISO_TIME'])
bad=set()
for sid,g in df.groupby('STORM_ID'):
    lons=g.sort_values('ISO_TIME')['LON'].values
    if len(lons)>1 and np.max(np.abs(np.diff(lons)))>90:bad.add(sid)
df=df[~df['STORM_ID'].isin(bad)]
print(f"Clean rows:{len(df)} Storms:{df['STORM_ID'].nunique()}")
X_all,y_all=[],[]
for _,g in df.groupby('STORM_ID'):
    g=g.sort_values('ISO_TIME');c=g[['LAT','LON']].values.astype(np.float32)
    if len(c)<SEQ_LEN+1:continue
    for i in range(SEQ_LEN,len(c)):X_all.append(c[i-SEQ_LEN:i]);y_all.append(c[i])
X_raw=np.array(X_all,dtype=np.float32);y_raw=np.array(y_all,dtype=np.float32)
print(f"Sequences:{len(X_raw)}")
split=int(len(X_raw)*0.8)
X_tr,X_te=X_raw[:split],X_raw[split:]
y_tr,y_te=y_raw[:split],y_raw[split:]
scaler=MinMaxScaler()
scaler.fit(X_tr.reshape(-1,2))
X_train=scaler.transform(X_tr.reshape(-1,2)).reshape(X_tr.shape)
X_test=scaler.transform(X_te.reshape(-1,2)).reshape(X_te.shape)
y_train=scaler.transform(y_tr);y_test=scaler.transform(y_te)
print(f"LON range:{scaler.data_min_[1]:.1f} to {scaler.data_max_[1]:.1f}")
model=Sequential([LSTM(128,return_sequences=True,input_shape=(SEQ_LEN,2)),Dropout(0.15),LSTM(64,return_sequences=True),Dropout(0.15),LSTM(32),Dense(32,activation='relu'),Dense(16,activation='relu'),Dense(2)],name='cyclone_lstm')
model.compile(optimizer=tf.keras.optimizers.Adam(5e-4),loss='huber')
model.fit(X_train,y_train,epochs=EPOCHS,batch_size=BATCH_SIZE,validation_split=0.1,callbacks=[EarlyStopping(monitor='val_loss',patience=10,restore_best_weights=True,verbose=1),ReduceLROnPlateau(monitor='val_loss',factor=0.5,patience=5,min_lr=1e-6,verbose=1)],verbose=1)
yp=scaler.inverse_transform(model.predict(X_test,verbose=0));yt=scaler.inverse_transform(y_test)
for i in range(3):print(f"True:({yt[i,0]:.2f},{yt[i,1]:.2f}) Pred:({yp[i,0]:.2f},{yp[i,1]:.2f})")
def hav(a,b,c,d):
    R=6371;dl=np.radians(c-a);dn=np.radians(d-b)
    return R*2*np.arcsin(np.sqrt(np.clip(np.sin(dl/2)**2+np.cos(np.radians(a))*np.cos(np.radians(c))*np.sin(dn/2)**2,0,1)))
e=hav(yt[:,0],yt[:,1],yp[:,0],yp[:,1]);mae=float(np.mean(e))
print(f"Cyclone MAE:{mae:.2f}km (paper=12.4km)")
print("TARGET MET" if mae<=15 else "CLOSE" if mae<=40 else "CHECK PREDS")
model.save(model_path)
with open(scaler_path,'wb') as f:pickle.dump(scaler,f)
print(f"Saved:{model_path}")
