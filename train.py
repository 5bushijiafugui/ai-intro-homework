from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# 1. 加载数据：1797 张 8x8 手写数字图片
digits = load_digits()
X = digits.data      # 每张图拉平成 64 个像素值
y = digits.target    # 对应数字 0-9

# 2. 分成练习题和考试题
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. 训练模型：K 近邻，看最近的 5 个邻居投票
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)

# 4. 用没见过的题考试
y_pred = model.predict(X_test)
print("准确率：", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# 5. 画混淆矩阵并存成图片
ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
plt.title("Handwritten Digit Recognition")
plt.savefig("confusion_matrix.png", dpi=150, bbox_inches="tight")
print("混淆矩阵已保存为 confusion_matrix.png")
