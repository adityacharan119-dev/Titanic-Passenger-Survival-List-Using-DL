import streamlit as st
import pickle
import pandas as pd
from tensorflow.keras.models import load_model

pclass=st.slider('passenger is travelling in which class',1,3)
sex=st.selectbox("passenger gender",['male','female'])
sibsp=st.slider("total number of siblings and spouse of passenger are travelling",1,8)
parch=st.slider("total number of parents and child travelling:",0,6)
fare=st.number_input('fare paid by passenger')
embarked=st.selectbox("passengers boarding point",['Southhampton','Cherbourg','Queenstown'])


data=pd.DataFrame([{'Pclass': pclass, 'Sex' :sex, 'SibSp' : sibsp, 'Parch': parch, 'Fare':fare,
       'Embarked':embarked}])



model=load_model('model.h5')

with open("label_encoder.pkl",'rb') as file :
    le=pickle.load(file)

with open("onehotencoder.pkl",'rb') as file :
    ohe=pickle.load(file) 

with open("standardscale.pkl",'rb') as file :
    ss=pickle.load(file) 


data['Sex']=le.transform(data['Sex'])
embarked=ohe.transform(data[['Embarked']])
embarked=pd.DataFrame(embarked,columns=ohe.get_feature_names_out())

data=pd.concat([data.drop(columns=['Embarked']),embarked],axis=1)

data[['Pclass','SibSp','Parch','Fare']]=ss.transform(data[['Pclass','SibSp','Parch','Fare']])





y=model.predict(data)

y=y[0][0]

def Chance(num):
    if num > 0.5 :
        return "survived"
    else :
         return 'RIP'

if st.button('passenger survival prediction') :

    st.write("passenger survival probability:",y)
    st.write(Chance(y)) 
