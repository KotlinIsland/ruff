use lsp_types::{Position, Range};
use ruff_db::system::SystemPath;
use ty_server::ClientOptions;
use crate::TestServerBuilder;

#[test]
fn provide_str_type() -> anyhow::Result<()> {
    let workspace_root = SystemPath::new("src");
    let foo = SystemPath::new("src/foo.py");
    let foo_content = "\
class C:
    pass
def foo() -> C:
    return C()
";

    let mut server = TestServerBuilder::new()?
        .with_workspace(workspace_root, Some(ClientOptions::default()))?
        .with_file(foo, foo_content)?
        .enable_pull_diagnostics(true)
        .build()?
        .wait_until_workspaces_are_initialized()?;

    server.open_text_document(foo, &foo_content, 1);
    let provide_type_response = server.provide_type_request(
        foo,
        Range::new(
            Position::new(3, 11),
            Position::new(3, 14)
        )
    )?;

    insta::assert_debug_snapshot!(provide_type_response);

    Ok(())
}

#[test]
fn provide_nested_class_type() -> anyhow::Result<()> {
    let workspace_root = SystemPath::new("src");
    let foo = SystemPath::new("src/foo.py");
    let foo_content = "\
class A:
    class B:
        pass

b = A.B()
b
";

    let mut server = TestServerBuilder::new()?
        .with_workspace(workspace_root, Some(ClientOptions::default()))?
        .with_file(foo, foo_content)?
        .enable_pull_diagnostics(true)
        .build()?
        .wait_until_workspaces_are_initialized()?;

    server.open_text_document(foo, &foo_content, 1);
    let provide_type_response = server.provide_type_request(
        foo,
        Range::new(
            Position::new(5, 0),
            Position::new(5, 1)
        )
    )?;

    insta::assert_debug_snapshot!(provide_type_response);

    Ok(())
}


#[test]
fn provide_generic_class_type() -> anyhow::Result<()> {
    let workspace_root = SystemPath::new("src");
    let foo = SystemPath::new("src/foo.py");
    let foo_content = "\
class A[T]:
    i: T
    def __init__(self, i: T):
        self.i = i

class B:
    pass

a = A(B())
a
";

    let mut server = TestServerBuilder::new()?
        .with_workspace(workspace_root, Some(ClientOptions::default()))?
        .with_file(foo, foo_content)?
        .enable_pull_diagnostics(true)
        .build()?
        .wait_until_workspaces_are_initialized()?;

    server.open_text_document(foo, &foo_content, 1);
    let provide_type_response = server.provide_type_request(
        foo,
        Range::new(
            Position::new(9, 0),
            Position::new(9, 1)
        )
    )?;

    insta::assert_debug_snapshot!(provide_type_response);

    Ok(())
}

#[test]
fn provide_integer_literal_type() -> anyhow::Result<()> {
    let workspace_root = SystemPath::new("src");
    let foo = SystemPath::new("src/foo.py");
    let foo_content = "\
a = 1
a
";

    let mut server = TestServerBuilder::new()?
        .with_workspace(workspace_root, Some(ClientOptions::default()))?
        .with_file(foo, foo_content)?
        .enable_pull_diagnostics(true)
        .build()?
        .wait_until_workspaces_are_initialized()?;

    server.open_text_document(foo, &foo_content, 1);
    let provide_type_response = server.provide_type_request(
        foo,
        Range::new(
            Position::new(1, 0),
            Position::new(1, 1)
        )
    )?;

    insta::assert_debug_snapshot!(provide_type_response);

    Ok(())
}

#[test]
fn provide_callable_type() -> anyhow::Result<()> {
    let workspace_root = SystemPath::new("src");
    let foo = SystemPath::new("src/foo.py");
    let foo_content = "\
def a() -> int:
    return 1
a()
";

    let mut server = TestServerBuilder::new()?
        .with_workspace(workspace_root, Some(ClientOptions::default()))?
        .with_file(foo, foo_content)?
        .enable_pull_diagnostics(true)
        .build()?
        .wait_until_workspaces_are_initialized()?;

    server.open_text_document(foo, &foo_content, 1);
    let provide_type_response = server.provide_type_request(
        foo,
        Range::new(
            Position::new(2, 0),
            Position::new(2, 1)
        )
    )?;

    insta::assert_debug_snapshot!(provide_type_response);

    Ok(())
}

#[test]
fn provide_class_local_to_function_type() -> anyhow::Result<()> {
    let workspace_root = SystemPath::new("src");
    let foo = SystemPath::new("src/foo.py");
    let foo_content = "\
def a():
    class A:
        pass
    a = A()
    a
";

    let mut server = TestServerBuilder::new()?
        .with_workspace(workspace_root, Some(ClientOptions::default()))?
        .with_file(foo, foo_content)?
        .enable_pull_diagnostics(true)
        .build()?
        .wait_until_workspaces_are_initialized()?;

    server.open_text_document(foo, &foo_content, 1);
    let provide_type_response = server.provide_type_request(
        foo,
        Range::new(
            Position::new(4, 4),
            Position::new(4, 5)
        )
    )?;

    insta::assert_debug_snapshot!(provide_type_response);

    Ok(())
}

#[test]
fn provide_type_variable_type() -> anyhow::Result<()> {
    let workspace_root = SystemPath::new("src");
    let foo = SystemPath::new("src/foo.py");
    let foo_content = "\
class A[T1]:
    def f[T2](self, t: T1 | T2):
        t
";

    let mut server = TestServerBuilder::new()?
        .with_workspace(workspace_root, Some(ClientOptions::default()))?
        .with_file(foo, foo_content)?
        .enable_pull_diagnostics(true)
        .build()?
        .wait_until_workspaces_are_initialized()?;

    server.open_text_document(foo, &foo_content, 1);
    let provide_type_response = server.provide_type_request(
        foo,
        Range::new(
            Position::new(2, 8),
            Position::new(2, 9)
        )
    )?;

    insta::assert_debug_snapshot!(provide_type_response);

    Ok(())
}

#[test]
fn provide_class_type() -> anyhow::Result<()> {
    let workspace_root = SystemPath::new("src");
    let foo = SystemPath::new("src/foo.py");
    let foo_content = "\
class A:
    pass
A
";

    let mut server = TestServerBuilder::new()?
        .with_workspace(workspace_root, Some(ClientOptions::default()))?
        .with_file(foo, foo_content)?
        .enable_pull_diagnostics(true)
        .build()?
        .wait_until_workspaces_are_initialized()?;

    server.open_text_document(foo, &foo_content, 1);
    let provide_type_response = server.provide_type_request(
        foo,
        Range::new(
            Position::new(2, 0),
            Position::new(2, 1)
        )
    )?;

    insta::assert_debug_snapshot!(provide_type_response);

    Ok(())
}
