import { List, Datagrid, TextField, EmailField, EditButton, Create, Edit, SimpleForm, TextInput, SelectInput } from 'react-admin';

export const UserList = () => (
    <List>
        <Datagrid rowClick="edit">
            <TextField source="id" label="ID" />
            <TextField source="name" label="Имя" />
            <EmailField source="email" label="Email" />
            <TextField source="role" label="Роль" />
            <TextField source="level" label="Уровень" />
            <EditButton />
        </Datagrid>
    </List>
);

export const UserCreate = () => (
    <Create>
        <SimpleForm>
            <TextInput source="name" label="Имя" required fullWidth />
            <TextInput source="email" label="Email" type="email" required fullWidth />
            <TextInput source="password" label="Пароль" type="password" required fullWidth />
        </SimpleForm>
    </Create>
);

export const UserEdit = () => (
    <Edit>
        <SimpleForm>
            <TextInput source="id" disabled />
            <TextInput source="name" label="Имя" required fullWidth />
            <TextInput source="email" label="Email" type="email" required fullWidth />
            <SelectInput source="role" label="Роль" choices={[
                { id: 'user', name: 'User' },
                { id: 'admin', name: 'Admin' },
            ]} />
            <TextInput source="level" label="Уровень (Beginner/Expert и тд)" fullWidth />
        </SimpleForm>
    </Edit>
);