---
status: published
platforms:
  - zhihu
---

# C++ Coredump：常见第三方库的使用

> 我们在开发的过程中，都会用到第三方库。对于我们并不熟悉的模块，踩一些坑是难免的。甚至一些我们常用的功能，都有可能因疏忽导致问题。

## Case 1: protobuf 的 `CopyFrom` 类型不一致

`CopyFrom` 的常见用法是这样的：

``` cpp
a.CopyFrom(b);
```

什么时候会出现 coredump 呢？当 a、b 类型不一致的时候。这可能来源于一次无心之失，或者你并没有认真检查 a、b 的类型时。而这一点并不会在编译的时候暴露出来，因为它的函数签名中，入参是 `google::protobuf::Message` 类型，任何 protobuf 的 message 都是 `Message` 类型。因此在运行时，问题就会暴露出来。

没有什么特别好的解决办法？就是写的时候注意 + 充分的测试。

## Case 2: jsoncpp 类型错误

出问题的 case 是这样的：

``` cpp
std::string name = json_name.asString();
```

这里出现 coredump 的直接原因是变量 `json_name` 并非是一个字符串类型。根本原因在于 json 和 protobuf 不一样，是不进行强类型校验的传输协议。jsoncpp 这个库也不会在内部替你校验。可能在大部分的情况下都是：`name: "1234"`，偶尔出现了一个 `name: 1234`，对面把它设置成了 int 类型，当时这段代码就会 coredump。

解决办法如下，使用 `asXxx()` 函数时，先使用 `isXxx()` 进行判断，比如：

``` cpp
if (json_name.isString()) {
  std::string name = json_name.asString();
}
```

## Case 3: RPC 接口返回没有进行 `Closure` 回调

这个就不再展示相关代码了问题在于，某些基于 Protobuf RPC 接口的框架会通过 `Closure` 表示请求结束后的回调。服务端完成处理后，需要调用类似 `done->Run()` 的方法，通知框架本次请求已经结束。

`Closure` 回调本身涉及到 RPC 接口的资源释放等，如果不进行回调的话可能导致资源不释放，最终导致系统的资源耗尽，无法再对外提供服务。

解决办法也比较直观“加上 `Closure` 回调”。一些 RPC 框架都提供了基于 RAII 的守卫类，比如 ClosureGuard 一类的工具，可以使用它进行自动管理。

## 总结

除了必要的谨慎评估是否要引入第三方库，具体使用时还要详细阅读文档等，上线前要经过充分的测试。第三方库一般建议使用“久经考验”的那种，出了问题社区或者同伴能帮你解决。