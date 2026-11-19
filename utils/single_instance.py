"""单实例守卫：QLocalServer/QLocalSocket（Windows 下是命名管道，进程退出自动清理）。

already_running() 命中时先 notify_running_instance() 唤起已有窗口，再由调用方
弹窗询问是否仍要启动新实例。
"""
from PyQt6.QtNetwork import QLocalServer, QLocalSocket


# 持有已创建的 server 引用：无父对象的 QLocalServer 若调用方不保留，
# 会被 PyQt 垃圾回收导致监听静默关闭
_servers = []


def _key(name: str) -> str:
    return f"image-maker-{name}-single-instance"


def already_running(name: str, timeout_ms: int = 300) -> bool:
    sock = QLocalSocket()
    sock.connectToServer(_key(name))
    running = sock.waitForConnected(timeout_ms)
    sock.abort()
    return running


def notify_running_instance(name: str, timeout_ms: int = 300) -> bool:
    """连一下已运行实例的通道即可，服务端把"有连接"当作唤起窗口的信号。"""
    sock = QLocalSocket()
    sock.connectToServer(_key(name))
    ok = sock.waitForConnected(timeout_ms)
    if ok:
        sock.disconnectFromServer()
    return ok


def start_listen(name: str, on_show) -> QLocalServer | None:
    """监听单实例通道；任何客户端连入（探测或显式唤起）都调用 on_show()。

    不读数据内容：客户端可能在服务端进事件循环前就写完并断开，
    readyRead 的时序不可靠，"有连接"本身就是 show 信号。
    """
    QLocalServer.removeServer(_key(name))
    server = QLocalServer()

    def _on_connection():
        sock = server.nextPendingConnection()
        if sock is None:
            return
        try:
            on_show()
        finally:
            sock.disconnectFromServer()

    if not server.newConnection.connect(_on_connection):
        return None
    if not server.listen(_key(name)):
        return None
    _servers.append(server)
    return server
