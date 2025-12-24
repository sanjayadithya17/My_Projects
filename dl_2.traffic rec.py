import cv2
import imutils

cascade_src='cars.xml'
car_cascade=cv2.CascadeClassifier(cascade_src)
cam=cv2.VideoCapture(0)
while True:
    _,img=cam.read()
    img=imutils.resize(img,width=800)
    gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    cars=car_cascade.detectMultiScale(gray,1.1,1)
    for (x,y,w,h) in cars:
        cv2.rectangle(img,(x,y),(x+w,y+h),(0,0,255),2)
        
    cv2.imshow("frame",img)
    n=len(cars)
    print("----------------------------------------------------")
    print('North :%d'%(n))
    if n>=8:
        print("north more traffic,please on Red Signal")
    else:
        print("no traffic")
    if cv2.waitKey(1)==ord('e'):
        break
cam.release()
cv2.destroyAllWindows()