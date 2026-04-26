import os


def simple_rename_files(path, s1, s2):
    """
    只替换指定目录下文件名的字符串，不修改文件夹名。
    """
    if not os.path.exists(path):
        print("路径不存在！")
        return

    count = 0
    # 获取目录下所有内容
    files = os.listdir(path)

    for filename in files:
        # 1. 构造完整路径
        old_path = os.path.join(path, filename)

        # 2. 必须是文件才处理 (跳过文件夹)
        if os.path.isfile(old_path):

            # 3. 检查文件名里是否有我们要替换的词
            if s1 in filename:
                new_filename = filename.replace(s1, s2)
                new_path = os.path.join(path, new_filename)

                # 防止重名覆盖
                if os.path.exists(new_path):
                    print(f"[跳过] 新文件名已存在: {new_filename}")
                    continue

                # 执行重命名
                os.rename(old_path, new_path)
                print(f"[修改] {filename} -> {new_filename}")
                count += 1

    print(f"完成！共修改了 {count} 个文件。")


if __name__ == "__main__":
    # --- 设置 ---
    # 你的文件夹路径 (记得加 r 防止转义)
    folder_path = r"../MovieRenders/EasternVillage/train2-30fps"
    old_str = "Factory"
    new_str = "EasternVillage"
    # -----------

    simple_rename_files(folder_path, old_str, new_str)