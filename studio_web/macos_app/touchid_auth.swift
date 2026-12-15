import Foundation
import LocalAuthentication

let reason = CommandLine.arguments.dropFirst().first ?? "氢画室管理操作需要验证 Mac 身份"
let context = LAContext()
var error: NSError?

guard context.canEvaluatePolicy(.deviceOwnerAuthentication, error: &error) else {
    fputs("Touch ID / 系统认证不可用: \(error?.localizedDescription ?? "unknown")\n", stderr)
    exit(2)
}

let sem = DispatchSemaphore(value: 0)
var ok = false
var errMsg = ""

context.evaluatePolicy(.deviceOwnerAuthentication, localizedReason: reason) { success, authError in
    ok = success
    if let authError = authError {
        errMsg = authError.localizedDescription
    }
    sem.signal()
}

_ = sem.wait(timeout: .now() + 60)
if ok {
    print("TOUCHID_OK")
    exit(0)
} else {
    fputs("认证失败: \(errMsg)\n", stderr)
    exit(1)
}
